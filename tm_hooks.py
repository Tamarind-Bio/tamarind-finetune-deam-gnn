"""Tracking hooks called from the vendored trainers (upstream/Deamid_GNN.py and upstream/ESM_deamidation.py).

The trainers run nested cross-validation (one model per fold, each restarting its epoch counter) and then retrain on the whole
training set for the mean best epoch count. One StepClock gives every fold and the retrain its own stretch of one increasing step
axis. What is reported:

  per epoch of a fold   train/loss, train/acc (GNN arm), val/loss, val/acc, val/prec, val/recall, val/f1, val/roc_auc, val/auprc, cv/fold
  per fold              cv/fold_best_val_f1 (the best epoch's F1, at the fold's last step)
  retrain epochs        retrain/train_loss, retrain/train_acc (GNN arm; the sequence arm computes none)
  summary file          cv means and standard deviations, test metrics, final step: read by train.py, which records the one
                        checkpoint and the final metrics once the model bundle exists

The two arms name the ROC AUC differently (`roc_auc` and `roc`); both are reported as `roc_auc`.
When a trainer runs without this repo (the import fails) every call is a no-op.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import tm_track

STATS = ("acc", "prec", "recall", "f1", "roc_auc", "auprc")
SUMMARY_ENV = "DEAM_GNN_SUMMARY"


def _normalise(stats: Mapping[str, Any] | None) -> dict[str, float]:
    out: dict[str, float] = {}
    for key, value in (stats or {}).items():
        out["roc_auc" if key == "roc" else key] = value
    return tm_track.numeric({k: out[k] for k in STATS if k in out})


class Tracker:
    def __init__(self, summary_path: str | os.PathLike[str] | None = None) -> None:
        self.clock = tm_track.StepClock()
        self.summary_path = summary_path or os.environ.get(SUMMARY_ENV)
        self.folds = 0
        self.fold: Any = None
        self.local = 0
        self.retrain_local = 0
        self.in_retrain = False
        self.cv: dict[str, float] = {}
        self.fold_epochs: list[int] = []
        self.mean_epochs: int | None = None

    # -- cross-validation ---------------------------------------------------------------------------
    def start_fold(self, fold: Any) -> None:
        if self.folds:
            self.clock.next_segment()
        self.folds += 1
        self.fold = fold
        self.local = 0

    def epoch(self, *, train_loss=None, train_acc=None, val_loss=None, val_acc=None, stats=None) -> None:
        """One epoch (GNN) or one boosting round (xgboost) of the current fold, at the next step."""
        self.local += 1
        metrics: dict[str, Any] = {"train/loss": train_loss, "train/acc": train_acc, "val/loss": val_loss, "val/acc": val_acc,
                                   "cv/fold": self.fold if isinstance(self.fold, (int, float)) else self.folds}
        for key, value in _normalise(stats).items():
            metrics[f"val/{key}"] = value
        tm_track.log(metrics, step=self.clock.step(self.local))

    def end_fold(self, best_stats: Mapping[str, Any], best_epoch: int) -> None:
        self.fold_epochs.append(int(best_epoch))
        tm_track.log({"cv/fold_best_val_f1": _normalise(best_stats).get("f1")}, step=self.clock.step(self.local))

    def cv_done(self, fold_stats: Sequence[Mapping[str, Any]], epoch_counts: Sequence[int], mean_epochs: int) -> None:
        """Mean and standard deviation across folds of each fold's best-epoch validation metrics."""
        rows = [_normalise(s) for s in fold_stats]
        for key in STATS:
            values = [r[key] for r in rows if key in r]
            if not values:
                continue
            mean = sum(values) / len(values)
            self.cv[f"cv/val_{key}_mean"] = mean
            self.cv[f"cv/val_{key}_std"] = math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))
        self.cv["cv/folds"] = float(len(rows))
        self.cv["cv/mean_epochs"] = float(mean_epochs)
        self.mean_epochs = int(mean_epochs)

    # -- final retrain on the whole training set -----------------------------------------------------
    def _begin_retrain(self) -> None:
        if not self.in_retrain:
            self.in_retrain = True
            self.clock.next_segment()

    def retrain_epoch(self, epoch: int, *, train_loss=None, train_acc=None) -> None:
        self._begin_retrain()
        self.retrain_local = int(epoch)
        tm_track.log({"retrain/train_loss": train_loss, "retrain/train_acc": train_acc}, step=self.clock.step(self.retrain_local))

    def finish(self, test_stats: Mapping[str, Any], bundle_path: str | os.PathLike[str]) -> None:
        """Write the summary train.py reads: the model bundle exists (it is written before the test evaluation)."""
        self._begin_retrain()
        final_step = self.clock.step(self.retrain_local + 1)
        summary = {
            "finalStep": final_step,
            "cv": self.cv,
            "test": {f"test/{k}": v for k, v in _normalise(test_stats).items()},
            "foldEpochs": self.fold_epochs,
            "meanEpochs": self.mean_epochs,
            "bundle": str(bundle_path),
        }
        if self.summary_path:
            Path(self.summary_path).write_text(json.dumps(summary, indent=2))
