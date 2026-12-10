"""Asparagine deamidation finetuning on Tamarind. Port of the built-in deam-gnn-finetune (tamarind-utils @ 902329d6f:
tool_scripts/run-deam-gnn-finetune.sh, run_scripts/run_deam_gnn.py, get_inputs.py `deam_gnn_finetune`), reporting through tm_track.

The training is the upstream pair of trainers, vendored in upstream/ with tracking hooks: nested cross-validation over the CSV's
cluster folds, then a final retrain on every training row for the mean best epoch count, then one evaluation on the held-out
(is_test) rows. The model that ships is that final retrain, saved as a format_version 2 bundle (model.pt); no cross-validation model
is ever saved. This file validates the inputs, runs the trainer, and once the bundle exists records ONE checkpoint holding it.
The predictor is in predictor.py.
"""

from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd
import tamarind as tm

import deam_port as dp
import tm_track


def _input_file(name: str) -> Path | None:
    """A file input: the environment variable of that name holds its path, or its name under /app/inputs."""
    raw = os.environ.get(name, "").strip()
    for candidate in (raw, f"/app/inputs/{raw}" if raw else "", f"/app/inputs/{name}"):
        if candidate and Path(candidate).is_file():
            return Path(candidate)
    folder = Path(f"/app/inputs/{name}")
    if folder.is_dir():
        files = sorted(p for p in folder.iterdir() if p.is_file())
        if files:
            return files[0]
    return None


def _structure_inputs() -> list[Path]:
    """The structureFiles input: a path, several paths, or a folder, from the environment or /app/inputs."""
    raw = os.environ.get("structureFiles", "").strip()
    found: list[Path] = []
    for candidate in (raw, f"/app/inputs/{raw}" if raw else "", "/app/inputs/structureFiles"):
        if not candidate:
            continue
        pieces = [p for p in candidate.split(os.pathsep) if p] if os.pathsep in candidate else [candidate]
        found = [f for piece in pieces for f in dp.file_paths(piece)]
        if found:
            break
    return found


@tm.training_run(
    gpu="T4",
    memory="12Gi",
    cpu=3,
    timeout_hours=16,  # the built-in has no hard timeout, so the platform default of 16 h applied
    hyperparameters={
        # Same names, defaults and bounds as the built-in form (tamarind-website src/job_settings.js, "deam-gnn-finetune").
        "epochs": tm.Int(20, 1, 200, description="Training epochs per cross-validation fold (the final model is retrained for the mean best epoch count)."),
        "learningRate": tm.Float(1e-4, 1e-6, 1e-2, description="Optimizer learning rate (AdamW)."),
        "windowSize": tm.Int(1, 1, 5, description="How many residues around each asparagine feed the classifier. 1 uses the site alone."),
        "gnnArchitecture": tm.Choice("GVP", ["GVP", "GAT", "GIN"], description="Graph neural network over the structure (structure-aware model only).",
                                     conditionals=[{"otherSettingName": "modelType", "checkType": "equals", "otherSettingValue": "structure-gnn"}]),
        "classifier": tm.Choice("mlp", ["mlp", "xgboost"], description="Head trained on the ESM2 embeddings (sequence-only model only). "
                                "With xgboost, epochs is the number of boosting rounds.",
                                conditionals=[{"otherSettingName": "modelType", "checkType": "equals", "otherSettingValue": "sequence-esm"}]),
    },
    objective=("cv/val_f1_mean", "max"),
    artifact="model",
    plots=[
        {"type": "curve", "metric": "val/f1"},
        {"type": "curve", "metric": "val/loss"},
        {"type": "curve", "metric": "train/loss"},
        {"type": "curve", "metric": "retrain/train_loss"},
        {"type": "distribution", "metric": "cv/val_f1_mean"},
        {"type": "distribution", "metric": "test/f1"},
        {"type": "scatter", "metric": "cv/val_f1_mean", "x": "learningRate"},
    ],
)
def main() -> None:
    hp = tm.hyperparameters()
    arm = os.environ.get("modelType", "").strip() or "structure-gnn"
    if arm not in dp.ARMS:
        raise dp.InputError(f"Unknown model type '{arm}'.")
    cutoff = dp.parse_cutoff(os.environ.get("labelColumn", "").strip() or "2")

    csv_file = _input_file("csvFile")
    if csv_file is None:
        raise dp.InputError("no training CSV: set the csvFile input")
    df = pd.read_csv(csv_file)
    label_col, cluster_col = dp.validate_training_csv(df, cutoff, arm)
    if note := dp.sequence_override_note(df):
        print(note, flush=True)

    work = Path(tempfile.mkdtemp(prefix="deam-gnn-work-"))
    structure_dir = work / "structures"
    if arm == "structure-gnn":  # the sequence-only model never reads a structure: an upload for it is ignored, not staged or checked
        have = dp.stage_structures(_structure_inputs(), structure_dir, require=True)
        dp.require_every_structure(df, have)
        # The trainer then drops every row whose chain or site its structure lacks, after validate_training_csv has passed on the
        # whole CSV: resolve the rows the way it will and refuse here if that leaves a fold, a fold's training rows or the held-out
        # rows unusable, or a chain longer than the model is sized for, instead of crashing in a later fold or after the retrain.
        dp.check_resolved_rows(df, cutoff, arm, dp.resolve_structure_rows(df, structure_dir, label_col))
    input_csv = work / "input.csv"
    shutil.copyfile(csv_file, input_csv)

    _log_datasets(df, label_col, cluster_col)

    train_dir = work / "deam_gnn_train"
    train_dir.mkdir()
    summary_file = work / "tm_summary.json"
    # Both arms start from this backbone, hard-coded upstream and the only weights the image bakes; the graph network
    # the structure-aware arm puts on top is trained from scratch, so `gnnArchitecture` is not a base model of its own.
    tm.base_model("facebook/esm2_t6_8M_UR50D")
    cmd, pattern = dp.build_train_command(sys.executable, arm, hp, cutoff, input_csv, structure_dir, train_dir)
    print("+ " + " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=str(dp.UPSTREAM), env=dp.trainer_env({"DEAM_GNN_SUMMARY": str(summary_file)}), check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"the trainer failed with exit code {proc.returncode}")

    bundles = sorted(glob.glob(str(train_dir / pattern)))
    if len(bundles) != 1:  # upstream can exit 0 having produced nothing: the bundle is what is asserted
        raise RuntimeError(f"expected exactly one {pattern} in {train_dir}, found {bundles}")
    bundle = Path(bundles[0])
    if bundle.stat().st_size == 0:
        raise RuntimeError(f"model bundle was not written ({bundle})")
    if not summary_file.is_file():
        raise RuntimeError("the trainer wrote no tracking summary (cv metrics and final step)")
    summary = json.loads(summary_file.read_text())

    final_step = int(summary["finalStep"])
    cv_metrics = tm_track.numeric(summary["cv"])
    if "cv/val_f1_mean" not in cv_metrics:
        raise RuntimeError("cross-validation produced no validation F1: nothing to register")
    sidecar = {
        "tool": "deam-gnn-finetune",
        "arm": "gnn" if arm == "structure-gnn" else "esm",
        "modelType": arm,
        "model": "model.pt",
        "bundleFormatVersion": 2,
        "baseCheckpoint": "facebook/esm2_t6_8M_UR50D",
        "labelColumn": label_col,
        "clusterColumn": cluster_col,
        "meanEpochs": summary.get("meanEpochs"),
        "foldEpochs": summary.get("foldEpochs"),
        "hyperparameters": hp,
    }
    # The bundle is what the predictor reads, and it exists only now (the final retrain): the one checkpoint holds it.
    tm_track.save_checkpoint(final_step, cv_metrics, lambda path: shutil.copyfile(bundle, path / "model.pt"), sidecar=sidecar)
    tm_track.log_final({**cv_metrics, **tm_track.numeric(summary["test"])}, best_step=final_step)
    print(f"done: cv/val_f1_mean {cv_metrics['cv/val_f1_mean']:.4f} over {int(cv_metrics.get('cv/folds', 0))} folds, "
          f"test {summary['test']}", flush=True)
    shutil.rmtree(work, ignore_errors=True)


def _log_datasets(df: pd.DataFrame, label_col: str, cluster_col: str) -> None:
    """train = every is_test == 0 row (what the final model trains on); validation = the same rows with their fold id, because
    each is validated once across the cross-validation (a different fold assignment is a different validation set); test = is_test == 1."""
    cols = [c for c in ("MolName", "Chain", "ResNum", label_col) if c in df.columns]
    train, test = df[df["is_test"] == 0], df[df["is_test"] == 1]
    tm_track.log_dataset_safe(train[cols], "train", name="is_test = 0")
    tm_track.log_dataset_safe(train[[*cols, cluster_col]], "validation", name=f"cross-validation folds ({cluster_col})")
    tm_track.log_dataset_safe(test[cols], "test", name="is_test = 1")


if __name__ == "__main__":
    main()
