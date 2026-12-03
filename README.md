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
| `win_1_cut_2_ClusterID` or `win_1_cut_5_ClusterID` | the cross-validation fold (at least two); rows with one id are held out together. Used as given: see the known defects about molecules whose sites have different ids |
| `is_test` | 1 marks held-out test rows (at least one); 0 trains |
| `Sequence` (optional) | when present, the trainers and the predictor read it instead of `ChainX_Seq` (upstream's `Data_Split.py` writes one equal to the selected chain's sequence); `ResNum` is then a position in it, and every value must be filled |

`labelColumn` picks which `Rate_cut_<n>` and `win_1_cut_<n>_ClusterID` pair is used. Every check of the built-in tool is kept and
refuses with a message before any GPU time is spent (columns, 0/1 labels, folds that have training rows, a structure for every
molecule), and this tool adds more (see Differences): every `ResNum` is a position inside its sequence, both classes remain in the
training rows of every fold, no two differently named structure files share one molecule key, and for the structure-aware model the
same folds checks hold on the rows whose structure actually resolves, with no chain longer than the model is sized for.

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
`csv` scores only each row's `ResNum`, which then must be a whole number; a blank one is not scored, with a note). Output `predictions.csv`, one row per scored asparagine:
`MolName`, `ChainSlot`, `ResNum`, `Residue`, `prob_deamidation`, `predicted_class` (>= 0.5), `arm`, `base_checkpoint` and for the
structure-aware model `AuthChain`, `structure_file`. A site outside its sequence, or not modelled in the structure, is skipped with a
printed warning, so there can be fewer rows than asparagines; a structure chain longer than the longest sequence the model was trained
on is refused (the model's weights are sized to that length). Models trained by this tool only. `model.pt` is a pickled PyTorch
dictionary loaded with `weights_only=False`: only serve models you trained.

## Differences from the built-in Tamarind tool

Changes the platform forces, that tracking needs, and the input checks, the chain-length guard and the all-site fix listed last:

- The built-in setting `task` is called **`modelType`**: the platform reserves `task` for tools that have a predictor.
- Hyperparameters that apply to one model type only (`gnnArchitecture`, `classifier`) are always shown; the built-in form hid them.
- Public image: `nvidia/cuda` base, the upstream conda environment, ESM-2 8M from the public Hugging Face repo at a pinned revision
  (the built-in baked it the same way). Nothing is fetched at run time.
- The two trainers carry tracking calls (`# tamarind-hook` in `upstream/`). The only other changes in `upstream/` are in
  `predict.py` and `process_seq_structure_data_deamid(site_col=None)` (default unchanged, so training is untouched), which `predict.py`
  uses for `sites=all`: the built-in resolved each row against a placeholder site (the first asparagine, or the CSV's own `ResNum`) and
  dropped the whole molecule when that one site was not in the structure, losing its other asparagines; now only the unmodelled site is
  skipped. `predict.py` also refuses a structure chain longer than the model's saved `max_len` (see below).
- Input checks the built-in does not have, each refusing before training or scoring what would otherwise fail later or return a wrong site:
  (1) every `ResNum` is a whole number from 1 to the length of its row's sequence (the built-in's sequence model read 0, a negative or a
  too-large number as a special or padding token, its structure model dropped such rows after the job had started, a blank crashed);
  (2) with any one fold held out, the other training rows hold both classes (the built-in's mlp and structure models crashed at that
  fold; its xgboost model trained a constant predictor and reported it); (3) no two differently named structure files share a molecule
  key (a MolName is matched to a file after dropping everything from its first underscore and every hyphen, and the built-in gave the
  alphabetically first of the files to every molecule with that key). One file for a key, serving several variants of one parent
  (`mAb.cif` for `mAb_1`, `mAb_2`), is still accepted as in the built-in. A fold whose validation rows hold one class still runs
  (its ROC AUC is NaN, as in the built-in);
  (4) for the structure-aware model, the trainer drops every row whose chain does not align to a structure chain or whose `ResNum` the
  structure does not model, after the checks on the CSV have passed; the loader is now run once before training and the fold checks
  (2) and the held-out rows are applied to the rows that survive (the built-in divided by zero on an empty fold, crashed on a one-class
  fold and on empty held-out rows only after the retrain, with the model already written);
  (5) for the structure-aware model, a structure chain with more residues than the longest sequence of the CSV (training) or of the
  model's training data (serving, saved in the bundle as `max_len`) is refused: the trainer tokenises each chain at that length but
  builds the graph from every modelled residue, so the built-in crashed on a size mismatch (GVP) or an edge index out of range (GAT, GIN);
  (6) with `sites=csv`, a `ResNum` that is not a whole number is refused (the built-in truncated 2.9 to residue 2 and crashed on text,
  inside the scoring step). A whole number outside the sequence is still skipped with a warning, and a blank one is not scored (a
  note is printed), as in the built-in;
  (7) when the CSV has a `Sequence` column the trainers read it instead of `ChainX_Seq` (upstream's own contract, kept): `ResNum` and the
  chain-length limit are now measured against that column (the built-in's check measured `ChainX_Seq`, so a shorter `Sequence` let a
  `ResNum` past its end train silently on a padding token in the sequence model and drop every row in the structure model), a blank
  value is refused (both trainers crash on it), and a `Sequence` that differs from the selected `ChainX_Seq` is used as given with a note
  in the log;
  (8) a sequence-only model ignores `structureFiles`, in training and in serving (it never reads one; the built-in staged any upload and
  refused a partial or structure-free one even for it);
  (9) two uploaded structure files that would be saved under one name (`batch1/m1.pdb` and `batch2/m1.pdb` in a zip, or the same name in
  two uploads) are refused, naming both: the folder layout is flat, so one would overwrite the other and the molecule would get the
  wrong coordinates (the built-in's move into the flat folder raised `Destination path ... already exists` on it);
  (10) the structure-aware model's `val/roc_auc`, `val/auprc` and `test/roc_auc`, `test/auprc` are computed from the positive-class
  probability, as the sequence-only model's are; the built-in's structure trainer ranked by the raw positive-class logit, which with
  two logits orders examples differently from the model's own decision, so these four numbers differ from the built-in's for the same
  run. Training, the loss, F1, the epoch kept and the objective are unchanged.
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
- A `Sequence` column that differs from the selected `ChainX_Seq` is used as given, not refused or replaced: the built-in's trainers read
  it the same way and upstream's `io_contract` honours a supplied column on purpose (a note is printed).
- A `ResNum` that is an in-range residue but not an asparagine is accepted: upstream keeps such rows with a printed warning (the
  shipped example data has none at its sites), so the check cannot require an asparagine.
- A MolName pairs with a structure by its key (everything from the first underscore on and every hyphen dropped), so one structure
  serves all variants of a parent; the matching rule is the built-in's (`normalize_name`) and is unchanged, only a clash is refused.
- The structure graph is built with `top_k=20` and `kNN_radius=-1`, neither of which the form exposes (the built-in passes neither). The
  loader reads the negative radius literally (no distance is at most -1), so every node keeps only its nearest neighbour, about 1.3
  edges per node once the graph is made undirected, not 20 (measured on a 30-residue helix: 40 directed edges; radius 8 gives 220).
  `ProteinGraphDataset_v2` is identical to upstream's, and the bundle records `kNN_radius=-1`, so training and serving agree. Kept.
- The fold column is used as given: both trainers split the rows by cluster id, row by row, and nothing checks that one molecule's
  sites share an id. Upstream's own `Data_Split.py` assigns ids by the local window sequence around each site (rows with the same
  window go to one fold), so sites of one molecule with different windows land in different folds in the data it produces, and the
  validation score can then include a molecule whose other sites trained the model. To hold a whole molecule out together, give its
  sites one id. The built-in form describes the column as grouped by molecule but does not check it either.

## Upstream and licences

Upstream code: [Shafayat115/Deam_GNN](https://github.com/Shafayat115/Deam_GNN), Apache-2.0 (`upstream/LICENSE.md`); `upstream/` is
Tamarind's patched copy of it (bundle persistence, chain resolution by alignment, the I/O contract), vendored unchanged apart from the
tracking calls, the `site_col=None` change and the chain-length guard in `predict.py` described under Differences. Weights: ESM-2 8M, Hugging Face `facebook/esm2_t6_8M_UR50D` (now `biohub/esm2_t6_8M_UR50D`) @
`c731040fcd8d73dceaa04b0a8e6329b345b0f5df`, licence MIT (Hugging Face model tag).

## Develop locally (CPU, no Docker)

The environment is `environment.yml` (the upstream CUDA export); the CI workflow shows an equivalent CPU install with pip.

```bash
python dev/bake_esm.py /tmp/esm                    # 30 MB: the ESM-2 8M cache
DEAM_GNN_ESM_CACHE=/tmp/esm python -m pytest tests -q   # trains and serves all three model types on a generated dataset
```

`tm_track.py` and `dev/check_conformance.py` are shared across the Tamarind finetuning repos and identical in each.
