"""CPU smoke through the REAL training and serving code of this tool: the vendored trainers (nested cross-validation, final
retrain, test evaluation) on a tiny dataset generated in code, then the predictor on the bundle, then the checker.

Nothing is stubbed. The structures are synthetic helices generated here (backbone atoms only), which is all the graph network reads.
The ESM-2 8M backbone (30 MB) comes from DEAM_GNN_ESM_CACHE, the Hugging Face cache layout the Dockerfile bakes; the tests are
skipped without it (CI downloads it).
"""

import csv
import io
import json
import math
import os
import random
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
CACHE = os.environ.get("DEAM_GNN_ESM_CACHE", "")

pytestmark = pytest.mark.skipif(
    not CACHE or not Path(CACHE).is_dir(), reason="set DEAM_GNN_ESM_CACHE to the baked ESM-2 8M cache (see the Dockerfile)"
)

THREE = {"A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE", "G": "GLY", "H": "HIS", "I": "ILE", "K": "LYS", "L": "LEU",
         "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN", "R": "ARG", "S": "SER", "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR"}
AA = "ACDEFGHIKLMPQRSTVWY"  # no N: the asparagines are placed by hand
N_SITES = (4, 13, 22)       # 1-based positions of the three asparagines of every molecule
MOLECULES = [f"m{i}" for i in range(1, 9)]
CLUSTERS = {"m1": 0, "m2": 0, "m3": 1, "m4": 1, "m5": 2, "m6": 2, "m7": 0, "m8": 1}  # m7, m8 are the held-out test molecules


def _sequences() -> dict[str, str]:
    rng = random.Random(11)
    seqs = {}
    for name in MOLECULES:
        residues = [rng.choice(AA) for _ in range(30)]
        for pos in N_SITES:
            residues[pos - 1] = "N"
        seqs[name] = "".join(residues)
    return seqs


def _helix_pdb(seq: str) -> str:
    """Backbone atoms (N, CA, C, O) of an ideal alpha helix: 2.3 A radius, 1.5 A rise, 100 degrees per residue."""
    lines, serial = [], 1
    for i, aa in enumerate(seq, start=1):
        angle = math.radians(100 * i)
        cx, cy, cz = 2.3 * math.cos(angle), 2.3 * math.sin(angle), 1.5 * i
        for atom, (dx, dy, dz) in (("N", (-1.2, 0.3, -0.4)), ("CA", (0, 0, 0)), ("C", (1.2, 0.5, 0.3)), ("O", (1.9, 1.5, 0.4))):
            x, y, z = cx + dx, cy + dy, cz + dz
            lines.append(f"ATOM  {serial:5d}  {atom:<3s} {THREE[aa]} A{i:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           {atom[0]:>2s}")
            serial += 1
    lines.append("END")
    return "\n".join(lines) + "\n"


def _training_csv(path: Path) -> Path:
    seqs = _sequences()
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["MolName", "Chain", "ResNum", "ChainA_Seq", "Rate_cut_2", "win_1_cut_2_ClusterID", "is_test"])
        for name in MOLECULES:
            for k, pos in enumerate(N_SITES):
                writer.writerow([name, "A", pos, seqs[name], (k + MOLECULES.index(name)) % 2, CLUSTERS[name], int(name in ("m7", "m8"))])
    return path


def _structures_zip(path: Path) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        for name, seq in _sequences().items():
            archive.writestr(f"structures/{name}.pdb", _helix_pdb(seq))
    return path


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("TAMARIND_RUN_DIR", str(tmp_path / "run"))
    monkeypatch.setenv("TAMARIND_HYPERPARAMETERS", "")
    monkeypatch.setenv("TAMARIND_METRICS_FILE", "")
    monkeypatch.setenv("DEAM_GNN_ESM_CACHE", CACHE)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("csvFile", str(_training_csv(tmp_path / "train.csv")))
    monkeypatch.setenv("structureFiles", str(_structures_zip(tmp_path / "structures.zip")))
    monkeypatch.setenv("labelColumn", "2")
    monkeypatch.chdir(ROOT)
    monkeypatch.syspath_prepend(str(ROOT))
    return tmp_path


def _train_and_serve(env, monkeypatch, model_type: str, extra: dict[str, str]):
    for key, value in {"modelType": model_type, "epochs": "2", "windowSize": "1", **extra}.items():
        monkeypatch.setenv(key, value)
    run_dir = env / "run"
    import train

    train.main()

    metrics = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]
    stepped = [m for m in metrics if "step" in m and "val/f1" in m]
    steps = [m["step"] for m in stepped]
    assert steps == sorted(steps) and len(set(steps)) == len(steps), "folds and the retrain share one increasing step axis"
    assert len(stepped) >= 3, "at least one epoch per fold (three folds)"  # early stopping may end a fold early
    final = [m for m in metrics if "cv/val_f1_mean" in m]
    assert final and "test/f1" in final[0], "the cv mean and the test metrics are logged at the checkpoint's step"
    datasets = {json.loads(line)["role"]: json.loads(line)["rows"] for line in (run_dir / "datasets.jsonl").read_text().splitlines()}
    assert datasets == {"train": 18, "validation": 18, "test": 6}

    records = [json.loads(line) for line in (run_dir / "checkpoints.jsonl").read_text().splitlines() if line.strip()]
    assert len(records) == 1 and records[0]["step"] == final[0]["step"]
    weights = Path(records[0]["path"])
    assert (weights / "model.pt").is_file()
    sidecar = json.loads((weights / "tamarind_sidecar.json").read_text())
    assert sidecar["modelType"] == model_type and sidecar["bundleFormatVersion"] == 2

    out = {}
    # one CSV row per site: "all" scores every asparagine of each row's sequence (3 each), "csv" only the row's own ResNum
    for sites, expected_rows in (("all", 3 * 3 * len(MOLECULES)), ("csv", 3 * len(MOLECULES))):
        preds = env / f"preds_{sites}.csv"
        cmd = [sys.executable, "-m", "tamarind.finetune", "predict", "--predictor", "predictor.py:DeamGnnModel", "--weights", str(weights),
               "--input", f"csvFile={env / 'train.csv'}", "--input", f"sites={sites}", "--out", str(preds)]
        if model_type == "structure-gnn":
            cmd += ["--input", f"structureFiles={env / 'structures.zip'}"]
        done = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, check=False)
        assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
        rows = list(csv.DictReader(preds.open()))
        assert len(rows) == expected_rows
        assert all(0.0 <= float(r["prob_deamidation"]) <= 1.0 and r["predicted_class"] in ("0", "1") for r in rows)
        assert {r["Residue"] for r in rows} == {"N"} and {int(r["ResNum"]) for r in rows} == set(N_SITES)
        out[sites] = preds

    check = subprocess.run(
        [sys.executable, "dev/check_conformance.py", str(run_dir), "--objective", "cv/val_f1_mean:max", "--require-file", "tamarind_sidecar.json",
         "--require-file", "model.pt", "--source", "train.py", "predictor.py", "--predictions", str(out["all"]),
         "--columns", "prob_deamidation,predicted_class"],
        capture_output=True, text=True, cwd=ROOT, check=False,
    )
    assert check.returncode == 0, check.stdout + check.stderr


def test_structure_aware_arm(env, monkeypatch):
    _train_and_serve(env, monkeypatch, "structure-gnn", {"gnnArchitecture": "GVP"})


def test_sequence_only_arm_mlp(env, monkeypatch):
    monkeypatch.delenv("structureFiles")
    _train_and_serve(env, monkeypatch, "sequence-esm", {"classifier": "mlp"})


def test_sequence_only_arm_xgboost(env, monkeypatch):
    monkeypatch.delenv("structureFiles")
    _train_and_serve(env, monkeypatch, "sequence-esm", {"classifier": "xgboost", "epochs": "3"})


def test_input_checks_refuse_what_the_built_in_refuses(tmp_path):
    import pandas as pd

    import deam_port as dp

    good = pd.read_csv(_training_csv(tmp_path / "t.csv"))
    assert dp.validate_training_csv(good, "2", "structure-gnn") == ("Rate_cut_2", "win_1_cut_2_ClusterID")
    for frame, message in [
        (good.drop(columns=["is_test"]), "missing required column"),
        (good.assign(is_test=0), "No held-out rows"),
        (good.assign(Rate_cut_2=0), "needs both classes"),
        (good.assign(win_1_cut_2_ClusterID=0), "at least two distinct"),
        (good.assign(Rate_cut_2=2), "must be 0 or 1"),
        (good.assign(Chain="B"), "no sequence"),
    ]:
        with pytest.raises(dp.InputError, match=message):
            dp.validate_training_csv(frame, "2", "structure-gnn")
    with pytest.raises(dp.InputError, match="Label threshold"):
        dp.parse_cutoff("3")
    with pytest.raises(dp.InputError, match="No structure was uploaded"):
        dp.require_every_structure(good, {"m1"})
    # a zip member never decides where its file lands
    evil = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil, "w") as archive:
        archive.writestr("../../escape.pdb", _helix_pdb("ACDEFGH"))
        archive.writestr("ok/m1.pdb", io.StringIO(_helix_pdb("ACDEFGH")).read())
    have = dp.stage_structures([evil], tmp_path / "structs", require=True)
    assert have == {"m1", "escape"} and not (tmp_path.parent / "escape.pdb").exists()
