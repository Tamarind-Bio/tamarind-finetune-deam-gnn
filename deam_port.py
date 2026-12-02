"""Input checks, structure staging and the trainer command of the deam-gnn finetuning tool.

Ported from tamarind-utils @ 902329d6fde8543587ff656785029af3b68cfbf8:
  - get_inputs.py:17003-17148 (`_deam_gnn_mol_key`, `_deam_gnn_structures`, `_deam_gnn_require_every_structure`,
    `_deam_gnn_check_sequences`, `deam_gnn_finetune`) and 17150-17172 (`deam_gnn_inference` input checks)
  - run_scripts/run_deam_gnn.py:1-131 (the trainer argv per arm, the bundle lookup)
Every check guards a failure the upstream trainers report badly or only after training has finished.
"""

from __future__ import annotations

import os
import re
import shutil
import zipfile
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
UPSTREAM = ROOT / "upstream"

STRUCTURE_EXTS = (".cif", ".mmcif", ".pdb", ".ent")
GNN_ARCHITECTURES = {"GVP": 0, "GAT": 2, "GIN": 4}
ARMS = ("structure-gnn", "sequence-esm")
DEFAULT_ESM_CACHE = "/opt/deam-gnn/esm_models"


class InputError(ValueError):
    """The submission is wrong in a way the customer can fix (the built-in raised TamarindInputError)."""


# ------------------------------------------------------------------------------------------------ CSV checks

def check_sequences(df: pd.DataFrame) -> None:
    seq_cols = [c for c in df.columns if re.fullmatch(r"Chain[A-F]_Seq", str(c))]
    missing = [c for c in ("MolName", "Chain") if c not in df.columns]
    if missing or not seq_cols:
        need = missing + ([] if seq_cols else ["ChainA_Seq..ChainF_Seq"])
        raise InputError(f"The CSV is missing required column(s): {', '.join(need)}.\nAvailable columns: {list(df.columns)[:20]}")
    if df.empty:
        raise InputError("The uploaded CSV has no rows.")
    # Chain is a slot letter selecting Chain<letter>_Seq, not a structure chain id.
    bad = []
    for i, row in df.iterrows():
        col = f"Chain{str(row['Chain']).strip()}_Seq"
        seq = row.get(col) if col in df.columns else None
        if not isinstance(seq, str) or not seq.strip():
            bad.append((i + 2, str(row["Chain"]).strip(), col))
    if bad:
        line, slot, col = bad[0]
        raise InputError(
            f"{len(bad)} row(s) have a Chain value with no sequence: CSV line {line} has Chain={slot!r}, which reads column "
            f"{col!r}, and that column is missing or empty. Chain is the letter of the ChainX_Seq column holding the site's sequence."
        )


def label_columns(cutoff: str) -> tuple[str, str]:
    return f"Rate_cut_{cutoff}", f"win_1_cut_{cutoff}_ClusterID"


def parse_cutoff(raw) -> str:
    try:
        value = float(raw)
    except (TypeError, ValueError):
        value = None
    if value not in (2.0, 5.0):
        raise InputError(f"Label threshold must be 2 or 5, got '{raw}'.")
    return str(int(value))


def validate_training_csv(df: pd.DataFrame, cutoff: str, arm: str) -> tuple[str, str]:
    """The checks of get_inputs.deam_gnn_finetune. Returns (label column, cluster column)."""
    check_sequences(df)
    label_col, cluster_col = label_columns(cutoff)
    missing = [c for c in ("ResNum", "is_test", label_col, cluster_col) if c not in df.columns]
    if missing:
        raise InputError(
            f"The training CSV is missing required column(s): {', '.join(missing)}.\n"
            f"'{label_col}' holds the 0/1 label, '{cluster_col}' assigns each site to a cross-validation fold, "
            "and 'is_test' (0/1) marks the held-out test rows."
        )
    # ResNum is the 1-based position of the site in the row's own sequence. The trainers do `int(ResNum) - 1` and use it as a window
    # centre: 0, a negative or a too-large number lands on a special or padding token (sequence model) or drops the row after the job
    # has started (structure model), a fraction is truncated, a blank crashes. None of them is a site, so none gets that far.
    resnum = pd.to_numeric(df["ResNum"], errors="coerce")
    lengths = df.apply(lambda row: len(str(row[f"Chain{str(row['Chain']).strip()}_Seq"]).strip()), axis=1)
    bad_site = ~((resnum % 1 == 0) & (resnum >= 1) & (resnum <= lengths))
    if bad_site.any():
        first = bad_site.idxmax()
        raise InputError(
            f"{int(bad_site.sum())} row(s) have a ResNum that is not a position in their sequence: CSV line {first + 2} has "
            f"ResNum={df.at[first, 'ResNum']!r} for a sequence of {lengths[first]} residues. ResNum is the 1-based position of the "
            "asparagine in the sequence column that Chain selects: a whole number from 1 to the sequence length."
        )
    is_test = pd.to_numeric(df["is_test"], errors="coerce")
    if is_test.isna().any() or not is_test.isin([0, 1]).all():
        raise InputError("Every 'is_test' value must be 0 (training) or 1 (held out); any other value would leave that row in neither set.")
    if (df["is_test"] == 1).sum() == 0:
        raise InputError("No held-out rows: at least one row needs is_test = 1 for the final evaluation.")
    labels = pd.to_numeric(df[label_col], errors="coerce")
    if labels.isna().any() or not labels.isin([0, 1]).all():
        raise InputError(f"Every '{label_col}' value must be 0 or 1.")
    clusters = pd.to_numeric(df[cluster_col], errors="coerce")
    given = df[cluster_col].notna()
    if clusters[given].isna().any() or (clusters[given] % 1 != 0).any():
        raise InputError(f"Every '{cluster_col}' value must be a whole number.")
    train = df["is_test"] == 0
    if labels[train].nunique() < 2:
        raise InputError(f"'{label_col}' needs both classes (0 and 1) among the training rows.")
    # Folds come from the WHOLE CSV, test rows included, exactly as the trainers build them: the structure trainer skips -1.
    folds = {int(x) for x in clusters.dropna().unique()}
    if arm == "structure-gnn":
        folds.discard(-1)
    empty = sorted(f for f in folds if not (train & (clusters == f)).any())
    if empty:
        raise InputError(
            f"'{cluster_col}' value(s) {empty[:10]} appear only on is_test = 1 rows, so their cross-validation fold would have no "
            "training rows to validate on. Give held-out rows a cluster id that some training rows share, or leave it blank."
        )
    if len(folds) < 2:
        raise InputError(
            f"Cross-validation needs at least two distinct '{cluster_col}' values (found {len(folds)}). "
            "Group sites by molecule so that no molecule appears in more than one fold."
        )
    # Each fold trains on every training row outside it, and both classes must be there: the sequence model's class weights
    # (compute_class_weight over [0, 1]) raise on one class and the structure model builds a one-class weight tensor for a two-class
    # loss, both only once the fold is reached. NaN cluster ids count as outside every fold, as in the trainers' `!=` filter.
    for fold in sorted(folds):
        remaining = labels[train & (clusters != fold)]
        if remaining.nunique() < 2:
            raise InputError(
                f"Cross-validation fold {fold} would train on a single class: with '{cluster_col}' = {fold} held out, the remaining "
                f"training rows have only these '{label_col}' values: {sorted({int(v) for v in remaining})}. Both classes (0 and 1) "
                "must remain in the training rows of every fold, so spread the 0 and 1 labels across the folds."
            )
    return label_col, cluster_col


# ------------------------------------------------------------------------------------------------ structures

def mol_key(name) -> str:
    """Mirrors normalize_name in the trainer: how a MolName pairs with a structure file stem."""
    return str(name).split("_")[0].replace("-", "")


def file_paths(value) -> list[Path]:
    """The files named by an input value: a path, a list of paths, or a directory (walked)."""
    if value in (None, "", []):
        return []
    items: Iterable = value if isinstance(value, (list, tuple)) else [value]
    out: list[Path] = []
    for item in items:
        path = Path(str(item))
        if path.is_dir():
            out.extend(sorted(p for p in path.rglob("*") if p.is_file()))
        elif path.is_file():
            out.append(path)
    return out


def stage_structures(files: Iterable[Path], dest: Path, require: bool) -> dict[str, set[str]]:
    """Stage structure uploads flat under `dest` (zips unpacked path-safely, one folder level flattened), or clear it.

    Cleared for every run, as the built-in does; `require` is set when the run cannot work without them.
    Returns {normalised MolName key: the file stems (extension dropped) that map to it}. The built-in returned the keys only; the
    stems are what lets require_every_structure see two different files claim one key.
    """
    shutil.rmtree(dest, ignore_errors=True)
    files = list(files)
    if not files:
        if require:
            raise InputError(
                "The structure-aware model needs a structure for every molecule in your CSV. "
                "Upload .cif/.pdb files (or a zip of them), or choose the sequence-only model."
            )
        return {}
    dest.mkdir(parents=True)
    for path in files:
        if path.suffix.lower() == ".zip":
            with zipfile.ZipFile(path) as archive:
                for member in archive.infolist():
                    base = os.path.basename(member.filename)
                    # Flat layout by file name: a member path never decides where a file lands (no `..`, no absolute paths).
                    if member.is_dir() or not base or base.startswith(".") or not base.lower().endswith(STRUCTURE_EXTS):
                        continue
                    with archive.open(member) as src, open(dest / base, "wb") as out:
                        shutil.copyfileobj(src, out)
        elif path.suffix.lower() in STRUCTURE_EXTS:
            shutil.copyfile(path, dest / path.name)
    found = [f for f in os.listdir(dest) if f.lower().endswith(STRUCTURE_EXTS)]
    if not found:
        raise InputError("No .cif or .pdb structures were found in the uploaded structure files.")
    have: dict[str, set[str]] = {}
    for name in found:
        stem = os.path.splitext(name)[0]
        have.setdefault(mol_key(stem), set()).add(stem)
    return have


def require_every_structure(df: pd.DataFrame, have: dict[str, set[str]]) -> None:
    """The loader drops a row whose molecule has no structure without an error: refuse a partial upload instead.

    Also refuses a molecule key that two differently named files claim (mAb_1.cif and mAb_2.cif both map to "mAb"): the loader
    hands the alphabetically first file to every molecule with that key, so the others silently train and score on the wrong
    coordinates. One file per key stays as it was (one structure may serve the variants mAb_1, mAb_2 of its parent mAb), and so does
    one stem in several formats (mAb.cif next to mAb.pdb: .cif is preferred).
    """
    missing = sorted({str(m) for m in df["MolName"] if mol_key(m) not in have})
    if missing:
        raise InputError(
            f"No structure was uploaded for {len(missing)} molecule(s): {', '.join(missing[:10])}{' ...' if len(missing) > 10 else ''}. "
            "Name each file after its MolName (e.g. mAb1.cif for MolName mAb1)."
        )
    used = {mol_key(m) for m in df["MolName"]}
    clashes = sorted((key, sorted(stems)) for key, stems in have.items() if key in used and len(stems) > 1)
    if clashes:
        shown = "; ".join(f"'{key}' <- {', '.join(stems)}" for key, stems in clashes[:5])
        raise InputError(
            f"{len(clashes)} molecule key(s) are claimed by more than one structure file: {shown}{' ...' if len(clashes) > 5 else ''}. "
            "A MolName is matched to a file by its key: everything from the first underscore on and every hyphen are dropped, so "
            "which file a molecule would get depends on file-name order. Rename the files so that each key belongs to one file "
            "(for example mAb_1.cif and mAb_2.cif -> MolNames and files mAb1 and mAb2)."
        )


# ------------------------------------------------------------------------------------------------ the trainer

def trainer_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """The trainers and predict.py import each other and tm_hooks: both directories go on PYTHONPATH."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(UPSTREAM), str(ROOT), env.get("PYTHONPATH", "")) if p)
    env.setdefault("DEAM_GNN_ESM_CACHE", DEFAULT_ESM_CACHE)
    env.update(extra or {})
    return env


def build_train_command(
    python: str, arm: str, hp: dict, cutoff: str, input_csv: Path, structure_dir: Path, train_dir: Path
) -> tuple[list[str], str]:
    """argv and the bundle file pattern, as run_deam_gnn.py `finetune()` builds them (always --cv: without it the upstream
    trainers parse their arguments and exit 0 having produced nothing)."""
    common = [
        "--data_file", str(input_csv), "--save_dir", str(train_dir), "--cv", "--rate_cutoff", cutoff,
        "--window_size", str(int(float(hp["windowSize"]))), "--n_epochs", str(int(float(hp["epochs"]))),
        "--lr", str(hp["learningRate"]), "--num_workers", "0",
    ]
    if arm == "structure-gnn":
        arch = hp["gnnArchitecture"]
        if arch not in GNN_ARCHITECTURES:
            raise InputError(f"Unknown graph architecture '{arch}'.")
        cmd = [python, str(UPSTREAM / "Deamid_GNN.py"), *common, "--structure_dir", str(structure_dir),
               "--model_choice", str(GNN_ARCHITECTURES[arch])]
        return cmd, "final_gnn_model_*.pt"
    if arm == "sequence-esm":
        cmd = [python, str(UPSTREAM / "ESM_deamidation.py"), *common, "--classifier", str(hp["classifier"]), "--model_choice", "frozen"]
        return cmd, "final_model_*.pt"
    raise InputError(f"Unknown model type '{arm}'.")
