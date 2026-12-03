#!/usr/bin/env python3
# Vendored from Shafayat115/Deam_GNN (Apache-2.0; licence in LICENSE.md) as a Tamarind-patched copy. One change, marked
# `tamarind-finetune-deam-gnn`: --sites all resolves each row on its chain alone, and a chain longer than the bundle's max_len is
# refused up front (both in predict_gnn).
"""Score asparagine deamidation sites from a bundle written by either training arm.

This is the `deam-gnn-inference` half of the pair. The finetune job trains on a
customer's own measured per-site rates and writes a bundle; this reads that bundle
back and scores sites on new molecules.

THE CONTRACT, and why it is read rather than reconstructed. Every architecture
setting comes out of the bundle's own `hparams`. Nothing is defaulted, inferred, or
re-derived from the inference input, because rebuilding a model with a different
window size, pooling mode, graph radius or `max_len` than it was trained with
produces a model that loads, runs, and scores a customer's molecules against an
architecture that never saw their data -- with no error at any point. Where the
bundle cannot supply something, this script REFUSES rather than guessing.

Three things are deliberately shared with the training scripts rather than
reimplemented here, because a second copy of any of them would be free to drift:

  - `LM_GNN_utils.indexing.window_token_indices` (residue -> token, ESM arm)
  - `Deamid_GNN.build_gnn_model_kwargs` and `MODEL_LIST` (GNN architecture)
  - `Deamid_GNN.process_seq_structure_data_deamid` (chain resolution + site index)

SITE SELECTION. The product question is "which asparagines in my molecule will
deamidate", so `--sites all` is the DEFAULT and scores every ASN. `--sites csv`
scores only the rows' own `ResNum`, which is what you want for re-scoring a
labelled set.

Usage:
  python predict.py --model model.pt --data_file in.csv --out scores.csv
  python predict.py --model gnn.pt --data_file in.csv --structure_dir Structure_data \\
      --out scores.csv
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

BUNDLE_FORMAT_VERSION = 2


# --------------------------------------------------------------------------- #
# bundle
# --------------------------------------------------------------------------- #

def load_bundle(path):
    """Read a bundle and REFUSE anything this script cannot honour exactly."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"no model bundle at {path}")
    if os.path.getsize(path) == 0:
        raise RuntimeError(f"model bundle at {path} is empty")

    bundle = torch.load(path, map_location="cpu", weights_only=False)

    if not isinstance(bundle, dict):
        raise RuntimeError(
            f"{path} is not a deam-gnn bundle (got {type(bundle).__name__}). A bare "
            f"state_dict is NOT loadable here: rebuilding the module needs the "
            f"architecture hyperparameters, which a bare state_dict does not carry."
        )

    version = bundle.get("format_version")
    if version != BUNDLE_FORMAT_VERSION:
        raise RuntimeError(
            f"bundle format_version {version!r}, this build requires "
            f"{BUNDLE_FORMAT_VERSION}. Version 1 bundles are NOT loadable: they omit "
            f"max_len, concat_AbLang2 and emb_dim, without which the GNN backbone "
            f"cannot be reconstructed at the shapes its state_dict was saved at. "
            f"Retrain rather than coercing this."
        )

    arm = bundle.get("arm")
    if arm not in ("esm", "gnn"):
        raise RuntimeError(f"bundle names an unknown arm {arm!r}")

    for key in ("base_checkpoint", "hparams"):
        if key not in bundle:
            raise RuntimeError(f"bundle is missing required key {key!r}")

    return bundle


class _HP:
    """Attribute view over the bundle's hparams dict.

    `build_gnn_model_kwargs` takes an object with attributes because that is how
    training calls it (with argparse's Namespace). Rather than change training's
    call shape, inference adapts -- and MISSING keys raise here instead of
    silently defaulting, which is the whole point.
    """

    def __init__(self, hp):
        self._hp = dict(hp)

    def __getattr__(self, name):
        try:
            return self._hp[name]
        except KeyError:
            raise AttributeError(
                f"bundle hparams has no {name!r}; refusing to substitute a default, "
                f"because an architecture setting guessed here scores the customer's "
                f"molecules against a model that never saw their data"
            ) from None


# --------------------------------------------------------------------------- #
# sites
# --------------------------------------------------------------------------- #

def declared_sequence(row, seq_col="Sequence"):
    if seq_col in row and isinstance(row[seq_col], str) and row[seq_col].strip():
        return row[seq_col].strip()
    slot = str(row["Chain"]).strip()
    return str(row[f"Chain{slot}_Seq"]).strip()


def sites_for_row(row, seq, mode, site_col="ResNum"):
    """0-based positions into the DECLARED sequence to score."""
    if mode == "csv":
        if site_col not in row or pd.isna(row[site_col]):
            return []
        return [int(row[site_col]) - 1]
    return [i for i, aa in enumerate(seq) if aa == "N"]


# --------------------------------------------------------------------------- #
# ESM arm
# --------------------------------------------------------------------------- #

def predict_esm(bundle, df, args):
    """Sequence-only scoring. No structures are read or required."""
    from transformers import EsmModel, AutoTokenizer
    from LM_GNN_utils.indexing import window_token_indices, tokenizer_max_length
    from ESM_deamidation import ESM_MLP_WindowClassifier

    hp = bundle["hparams"]
    ckpt = bundle["base_checkpoint"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    backbone = EsmModel.from_pretrained(ckpt, cache_dir=args.esm_cache,
                                        local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(ckpt, cache_dir=args.esm_cache,
                                              local_files_only=True)

    if int(backbone.config.hidden_size) != int(hp["hidden_size"]):
        raise RuntimeError(
            f"backbone hidden_size {backbone.config.hidden_size} != the "
            f"{hp['hidden_size']} recorded at training. The base checkpoint under "
            f"{args.esm_cache} is not the one this model was trained against."
        )

    rows, seqs, windows = [], [], []
    for idx, row in df.iterrows():
        seq = declared_sequence(row)
        seqs.append(seq)
        for pos in sites_for_row(row, seq, args.sites):
            if not (0 <= pos < len(seq)):
                print(f"WARNING: {row['MolName']} site {pos + 1} is outside its "
                      f"sequence ({len(seq)} residues); skipping.")
                continue
            windows.append((len(seqs) - 1,
                            window_token_indices(seq, pos, hp["window_size"],
                                                 tokenizer)))
            rows.append((idx, row, seq, pos))

    if not rows:
        raise RuntimeError(
            "no sites to score. With --sites all this means the input contains no "
            "asparagines at all, which is a fact about the input, not a success."
        )

    max_length = tokenizer_max_length(max(len(s) for s in seqs), tokenizer)

    if bundle["classifier"] == "mlp":
        model = ESM_MLP_WindowClassifier(
            backbone,
            hidden_size=int(hp["hidden_size"]),
            window_size=hp["window_size"],
            window_pooling=hp["window_pooling"],
            mlp_hidden=hp["mlp_hidden"],
            mlp_dropout=hp["mlp_dropout"],
            model_choice=hp["model_choice"],
        )
        model.load_state_dict(bundle["state_dict"])
        model.to(device).eval()

        probs = []
        with torch.no_grad():
            for start in range(0, len(windows), args.batch_size):
                chunk = windows[start:start + args.batch_size]
                enc = tokenizer([seqs[s] for s, _ in chunk], truncation=True,
                                max_length=max_length, padding="max_length",
                                return_tensors="pt")
                logits = model(enc["input_ids"].to(device),
                               enc["attention_mask"].to(device),
                               [w for _, w in chunk])
                probs.extend(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())

    elif bundle["classifier"] == "xgboost":
        import xgboost as xgb
        from ESM_deamidation import extract_features_xgboost

        backbone.to(device).eval()
        X = extract_features_xgboost(seqs, windows, tokenizer, max_length,
                                     backbone, hp["window_pooling"])
        clf = xgb.XGBClassifier()
        clf.load_model(bytearray(bundle["xgboost_json"], "utf-8"))
        probs = clf.predict_proba(X)[:, 1]

    else:
        raise RuntimeError(f"bundle names an unknown classifier "
                           f"{bundle['classifier']!r}")

    return _rows_to_frame(rows, probs, bundle, auth=None)


# --------------------------------------------------------------------------- #
# GNN arm
# --------------------------------------------------------------------------- #

def predict_gnn(bundle, df, args):
    """Structure-aware scoring. Requires --structure_dir."""
    from functools import partial  # noqa: F401  (MODEL_LIST is built with it)
    from torch_geometric.data import Batch
    from transformers import EsmModel, AutoTokenizer

    import Deamid_GNN as D
    from LM_GNN_utils.data_utils import ProteinGraphDataset_v2

    if not args.structure_dir:
        raise RuntimeError("the gnn arm needs --structure_dir; it scores coordinates, "
                           "not sequences")

    hp = bundle["hparams"]
    hps = _HP(hp)
    ckpt = bundle["base_checkpoint"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pretrained = EsmModel.from_pretrained(ckpt, cache_dir=args.esm_cache,
                                          local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(ckpt, cache_dir=args.esm_cache,
                                              local_files_only=True)

    # The loader needs a label column; inference has no labels, so stamp a constant
    # one. It is never read: `target` goes into all_data and nothing downstream of
    # here looks at it.
    work = df.copy()
    work["Sequence"] = work.apply(declared_sequence, axis=1)
    work["_infer_label"] = 0
    # tamarind-finetune-deam-gnn: the loader gates a row on its site being modelled and drops the whole row when it is not. That is
    # right for --sites csv (the row's own ResNum is the one site to score) and wrong for --sites all, where a placeholder (the
    # first asparagine, or the CSV's ResNum) that the structure lacks would drop every OTHER asparagine of the molecule with it.
    # So --sites all resolves the chain alone (site_col=None) and the loop below skips each unmodelled position on its own.
    data, missing = D.process_seq_structure_data_deamid(
        work, args.structure_dir, label_col="_infer_label",
        site_col="ResNum" if args.sites == "csv" else None,
        on_ambiguous=args.on_ambiguous)

    if not data:
        raise RuntimeError(
            f"no rows resolved against {args.structure_dir}: every one of "
            f"{len(missing)} was dropped. Scoring nothing is not a success."
        )

    # max_len comes from the BUNDLE, never from this input. It sizes parameters in
    # the backbone's unused-but-saved classifier head, so recomputing it from the
    # inference set would fail load_state_dict on a shape mismatch.
    max_len = int(hp["max_len"])
    # tamarind-finetune-deam-gnn: a resolved chain longer than max_len is tokenised at max_len + 2 and truncated while its graph keeps
    # every residue, so the model fails on a size mismatch (GVP) or an out-of-range edge index (GAT, GIN). Say so instead.
    from deam_port import require_chains_fit

    require_chains_fit(
        ((f"{df.loc[d['row_index'], 'MolName']} (chain {d['chain_id']})", len(d["seq"]), max_len) for d in data),
        f"This model was trained on chains of up to {max_len} residues (the longest sequence in its training data) and its weights are "
        "sized to that length. Remove these molecules, or retrain on data that includes sequences this long.",
    )
    gnn = ProteinGraphDataset_v2(data, tokenizer, max_len, 0, 16, hp["top_k"], 16,
                                 kNN_radius=hp["kNN_radius"],
                                 empty_graph=hp["empty_graph"])

    example_graph, _ = gnn[0]
    model_class = D.MODEL_LIST[hp["model_choice"]]
    model_kwargs = D.build_gnn_model_kwargs(model_class, example_graph, max_len, hps)
    backbone = D.get_model_instance(model_class, pretrained, None, **model_kwargs)

    model = D.EndToEndGNNwithMLP(
        backbone,
        int(hp["emb_dim"]),
        mlp_hidden_dim=int(hp.get("mlp_hidden_dim", 256)),
        window_size=hp["window_size"],
        window_pooling=hp["window_pooling"],
    )
    model.load_state_dict(bundle["state_dict"])
    model.to(device).eval()

    rows, probs = [], []
    with torch.no_grad():
        for gnn_idx, d in enumerate(data):
            idx = d["row_index"]
            row = df.loc[idx]
            seq = work.at[idx, "Sequence"]
            d2m = d["declared_to_modelled"]
            graph, _ = gnn[gnn_idx]
            batch = Batch.from_data_list([graph])

            for pos in sites_for_row(row, seq, args.sites):
                site_index = d2m.get(pos)
                if site_index is None:
                    print(f"WARNING: {row['MolName']} site {pos + 1} is not modelled "
                          f"in chain {d['chain_id']}; skipping rather than scoring a "
                          f"neighbouring residue.")
                    continue
                idxs = D.get_window_indices(site_index, len(d["seq"]),
                                            hp["window_size"])
                logits = model(batch, [0], [idxs])
                probs.append(torch.softmax(logits, dim=1)[0, 1].item())
                rows.append((idx, row, seq, pos))

    if not rows:
        raise RuntimeError("no site was both selected and modelled; nothing scored")

    chain_by_row = {d["row_index"]: d["chain_id"] for d in data}
    path_by_row = {d["row_index"]: d["structure_path"] for d in data}
    return _rows_to_frame(rows, probs, bundle,
                          auth=(chain_by_row, path_by_row))


# --------------------------------------------------------------------------- #
# output
# --------------------------------------------------------------------------- #

def _rows_to_frame(rows, probs, bundle, auth):
    out = []
    for (idx, row, seq, pos), p in zip(rows, probs):
        rec = {
            "MolName": row["MolName"],
            "ChainSlot": str(row["Chain"]).strip(),
            "ResNum": pos + 1,
            "Residue": seq[pos],
            "prob_deamidation": round(float(p), 6),
            "predicted_class": int(p >= 0.5),
            "arm": bundle["arm"],
            "base_checkpoint": bundle["base_checkpoint"],
        }
        if auth is not None:
            chain_by_row, path_by_row = auth
            rec["AuthChain"] = chain_by_row.get(idx)
            rec["structure_file"] = os.path.basename(path_by_row.get(idx, ""))
        out.append(rec)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="bundle written by a finetune run")
    ap.add_argument("--data_file", required=True, help="CSV of molecules to score")
    ap.add_argument("--out", default="deam_gnn_predictions.csv")
    ap.add_argument("--structure_dir", default=None, help="required for the gnn arm")
    ap.add_argument("--esm_cache",
                    default=os.environ.get("DEAM_GNN_ESM_CACHE", "/opt/deam-gnn/esm_models"),
                    help="the tokenizer/model are loaded with local_files_only=True, "
                         "so this must already contain the base checkpoint")
    ap.add_argument("--sites", choices=["all", "csv"], default="all",
                    help="all: score every asparagine (default). "
                         "csv: score only each row's own ResNum")
    ap.add_argument("--on_ambiguous", choices=["refuse", "first-best"],
                    default="first-best")
    ap.add_argument("--batch_size", type=int, default=16)
    args = ap.parse_args()

    bundle = load_bundle(args.model)
    print(f"Loaded bundle: arm={bundle['arm']} "
          f"format_version={bundle['format_version']} "
          f"base_checkpoint={bundle['base_checkpoint']}")

    df = pd.read_csv(args.data_file)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from LM_GNN_utils.io_contract import ensure_sequence_column
    df = ensure_sequence_column(df)
    print(f"Read {len(df)} rows from {args.data_file}")

    if bundle["arm"] == "esm":
        result = predict_esm(bundle, df, args)
    else:
        result = predict_gnn(bundle, df, args)

    result.to_csv(args.out, index=False)

    # The finetune arm can exit 0 having trained nothing; the same shape applies
    # here, so assert the artifact rather than the exit code.
    if not os.path.exists(args.out) or os.path.getsize(args.out) == 0:
        raise RuntimeError(f"predictions were not written to {args.out}")
    print(f"Wrote {len(result)} scored sites to {args.out} "
          f"({os.path.getsize(args.out):,} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
