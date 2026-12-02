# Asparagine deamidation (finetune)

Train a predictor of which asparagines in your antibodies will deamidate, from your own measured per-site rates, on Tamarind:
watch the cross-validation curves live, compare runs in **Finetuning > Experiments**, and score every asparagine of new
molecules with the trained model. Open source; fork it to change the training. It is a port of Tamarind's built-in
`deam-gnn-finetune` tool, so its defaults and behaviour are the same.

## What it trains

The method of [Deam_GNN](https://github.com/Shafayat115/Deam_GNN) (Ahmed et al., Briefings in Bioinformatics 2026): ESM-2 8M
embeddings of the site, either with a graph network over the 3D structure (`modelType` `structure-gnn`, GVP, GAT or GIN) or on
their own (`sequence-esm`, an MLP or XGBoost head). Training is **nested**: cross-validation over the CSV's cluster folds picks the
number of epochs, then one model is retrained on every training row for the mean best epoch count and evaluated once on the
held-out rows. That final retrain is the model you get.

Inputs: `csvFile`, `modelType`, `labelColumn` (2 or 5), and for the structure-aware model `structureFiles` (one `.cif` or `.pdb`
per `MolName`, named after it, or a zip of them). The CSV has one row per asparagine site:

| Column | Meaning |
|---|---|
| `MolName`, `Chain` | the molecule; `Chain` is the **letter of the `ChainX_Seq` column** that holds the site's sequence |
| `ChainA_Seq` ... `ChainF_Seq` | the sequences |
| `ResNum` | 1-based position of the asparagine in that sequence |
| `Rate_cut_2` or `Rate_cut_5` | the 0/1 label (both classes must occur among the training rows) |
| `win_1_cut_2_ClusterID` or `win_1_cut_5_ClusterID` | the cross-validation fold; group sites by molecule so none straddles two folds (at least two folds) |
| `is_test` | 1 marks held-out test rows (at least one); 0 trains |

`labelColumn` picks which `Rate_cut_<n>` and `win_1_cut_<n>_ClusterID` pair is used. Every check of the built-in tool is kept and
refuses with a message before any GPU time is spent (columns, 0/1 labels, folds that have training rows, a structure for every
molecule), and this tool adds three (see Differences): every `ResNum` is a position inside its sequence, both classes remain in the
training rows of every fold, and no two differently named structure files share one molecule key.

## Settings

| Setting | Type | Default | Meaning |
|---|---|---|---|
| `epochs` | int, 1 to 200 | 20 | Epochs per cross-validation fold (boosting rounds with XGBoost) |
| `learningRate` | float, 1e-6 to 1e-2 | 1e-4 | AdamW learning rate |
| `windowSize` | int, 1 to 5 | 1 | Residues around each asparagine that feed the classifier |
| `gnnArchitecture` | choice | GVP | GVP, GAT or GIN (structure-aware model only) |
| `classifier` | choice | mlp | mlp or xgboost (sequence-only model only) |

## What it reports

One increasing step axis runs through every fold and then the retrain. Per epoch of a fold: `train/loss` and `train/acc` (GNN arm
only), `val/loss`, `val/acc`, `val/prec`, `val/recall`, `val/f1`, `val/roc_auc`, `val/auprc`, and `cv/fold` (which fold the point is
from). Per fold: `cv/fold_best_val_f1`. During the retrain: `retrain/train_loss`, `retrain/train_acc` (GNN arm only; the sequence
arm computes no training loss). The sequence arm names its ROC AUC `roc`; it is reported as `val/roc_auc` like the other arm.

Objective: **`cv/val_f1_mean`, maximise**: the mean over folds of each fold's best-epoch validation F1. It exists only after all folds
have finished, so one checkpoint is recorded at the end, and it holds the shipped model. At that step the run logs the cross-validation
means and standard deviations of every metric (`cv/val_<metric>_mean`, `_std`, `cv/folds`, `cv/mean_epochs`) and the held-out test
metrics `test/acc`, `test/prec`, `test/recall`, `test/f1`, `test/roc_auc`, `test/auprc` (the final model on the `is_test` rows,
evaluated once). Datasets (`tm.log_dataset`): `train` (`is_test` = 0), `validation` (the same rows with their fold id, so a different
fold assignment is a different validation set) and `test` (`is_test` = 1).

**What the ranking measures.** `cv/val_f1_mean` scores the cross-validation models, not the shipped one: the shipped model is
retrained on all training rows with no validation, and no cross-validation model is kept. `test/*` is the number for the shipped model.

## Serving the model

`@tm.predictor` (`predictor.py`), T4 / 12 Gi. Inputs: `csvFile` (MolName, Chain and the `ChainX_Seq` columns; no labels),
`structureFiles` (needed by the structure-aware model, one per MolName), `sites` (`all` scores every asparagine, the default;
`csv` scores only each row's `ResNum`, which then must exist). Output `predictions.csv`, one row per scored asparagine:
`MolName`, `ChainSlot`, `ResNum`, `Residue`, `prob_deamidation`, `predicted_class` (>= 0.5), `arm`, `base_checkpoint` and for the
structure-aware model `AuthChain`, `structure_file`. A site outside its sequence, or not modelled in the structure, is skipped with a
printed warning, so there can be fewer rows than asparagines. Models trained by this tool only. `model.pt` is a pickled PyTorch
dictionary loaded with `weights_only=False`: only serve models you trained.

## Differences from the built-in Tamarind tool

Changes the platform forces, that tracking needs, and the input checks and the all-site fix listed last:

- The built-in setting `task` is called **`modelType`**: the platform reserves `task` for tools that have a predictor.
- Hyperparameters that apply to one model type only (`gnnArchitecture`, `classifier`) are always shown; the built-in form hid them.
- Public image: `nvidia/cuda` base, the upstream conda environment, ESM-2 8M from the public Hugging Face repo at a pinned revision
  (the built-in baked it the same way). Nothing is fetched at run time.
- The two trainers carry tracking calls (`# tamarind-hook` in `upstream/`). The only other change in `upstream/` is
  `process_seq_structure_data_deamid(site_col=None)` (default unchanged, so training is untouched), which `predict.py` uses for
  `sites=all`: the built-in resolved each row against a placeholder site (the first asparagine, or the CSV's own `ResNum`) and dropped
  the whole molecule when that one site was not in the structure, losing its other asparagines; now only the unmodelled site is skipped.
- Three input checks the built-in does not have, each refusing before training what would otherwise fail later or train on wrong data:
  (1) every `ResNum` is a whole number from 1 to the length of its row's sequence (the built-in's sequence model read 0, a negative or a
  too-large number as a special or padding token, its structure model dropped such rows after the job had started, a blank crashed);
  (2) with any one fold held out, the other training rows hold both classes (the built-in's mlp and structure models crashed at that
  fold; its xgboost model trained a constant predictor and reported it); (3) no two differently named structure files share a molecule
  key (a MolName is matched to a file after dropping everything from its first underscore and every hyphen, and the built-in gave the
  alphabetically first of the files to every molecule with that key). One file for a key, serving several variants of one parent
  (`mAb.cif` for `mAb_1`, `mAb_2`), is still accepted as in the built-in. A fold whose validation rows hold one class still runs
  (its ROC AUC is NaN, as in the built-in).
- One checkpoint at the end holds the bundle (`model.pt`) and `tamarind_sidecar.json`. The built-in's empty `results/` folder is not produced.
- Column pickers become plain inputs; the structure upload is a list of `.cif`/`.pdb`/`.zip` (no folder upload).
- `timeout_hours` is 16, the platform default the built-in ran under. T4 / 12 Gi as the built-in; the built-in's out-of-memory retry
  on bigger GPUs is not known to exist for custom tools.

## Known defects, kept as they are (faithful port)

- The structure arm keeps the best epoch of a fold by validation F1, the sequence arm by validation loss; the structure arm's early
  stopper watches loss.
- The shipped model is never validated (the retrain has no validation set), and the bundle is written before the test evaluation.
- Epochs restart at 1 in every fold, and the number of retrain epochs is the rounded mean of the folds' best epochs.
- `Deamid_GNN.py` ends with a large commented-out block.
- A `ResNum` that is an in-range residue but not an asparagine is accepted: upstream keeps such rows with a printed warning (the
  shipped example data has none at its sites), so the check cannot require an asparagine.
- A MolName pairs with a structure by its key (everything from the first underscore on and every hyphen dropped), so one structure
  serves all variants of a parent; the matching rule is the built-in's (`normalize_name`) and is unchanged, only a clash is refused.

## Upstream and licences

Upstream code: [Shafayat115/Deam_GNN](https://github.com/Shafayat115/Deam_GNN), Apache-2.0 (`upstream/LICENSE.md`); `upstream/` is
Tamarind's patched copy of it (bundle persistence, chain resolution by alignment, the I/O contract), vendored unchanged apart from the
tracking calls and the `site_col=None` change described under Differences. Weights: ESM-2 8M, Hugging Face `facebook/esm2_t6_8M_UR50D` (now `biohub/esm2_t6_8M_UR50D`) @
`c731040fcd8d73dceaa04b0a8e6329b345b0f5df`, licence MIT (Hugging Face model tag).

## Develop locally (CPU, no Docker)

The environment is `environment.yml` (the upstream CUDA export); the CI workflow shows an equivalent CPU install with pip.

```bash
python dev/bake_esm.py /tmp/esm                    # 30 MB: the ESM-2 8M cache
DEAM_GNN_ESM_CACHE=/tmp/esm python -m pytest tests -q   # trains and serves all three model types on a generated dataset
```

`tm_track.py` and `dev/check_conformance.py` are shared across the Tamarind finetuning repos and identical in each.
