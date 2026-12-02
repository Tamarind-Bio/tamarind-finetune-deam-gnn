#!/usr/bin/env python3
# Vendored from Shafayat115/Deam_GNN (Apache-2.0; licence in LICENSE.md) as a Tamarind-patched copy; unchanged here.
"""The ONE definition of what an input CSV must look like, shared by both arms.

WHY THIS EXISTS. The two arms disagreed about the same documented input, twice:

  - `Deamid_GNN.py` BUILT the `Sequence` column from each row's `Chain{slot}_Seq`;
    `ESM_deamidation.py` CONSUMED `df['Sequence']` and never built it. Upstream's own
    `Data/example.csv` has no such column, so the ESM arm raised
    `KeyError: 'Sequence'` on the line right after `pd.read_csv` -- it could not read
    the documented example format at all.
  - Separately, the two shipped different relative paths for the same ESM cache.

Both are the same failure: one contract, two implementations, no shared definition.
So the contract lives here and both arms call it. A third divergence has to get past
this file first.

`Chain` is a SLOT INDEX into that row's own `ChainA_Seq`..`ChainF_Seq` columns, not a
PDB chain id. That is the same trap the chain resolver exists for, and it is why the
sequence is selected by slot here rather than looked up by chain.
"""

SEQ_COL = "Sequence"
SLOT_COL = "Chain"


def ensure_sequence_column(df, seq_col=SEQ_COL, slot_col=SLOT_COL):
    """Return df with `seq_col` present, building it from the slot column if absent.

    An EXISTING column is honoured rather than overwritten: a caller who supplies the
    sequence directly means it, and silently rebuilding it from a slot letter would
    discard their input.

    Raises with a message that names the actual columns present, because the failure
    this replaces (`KeyError: 'Sequence'`) said nothing about what was wrong or how to
    fix it.
    """
    if seq_col in df.columns:
        return df

    if slot_col not in df.columns:
        raise KeyError(
            f"input CSV has neither a {seq_col!r} column nor a {slot_col!r} column to "
            f"build one from. Columns present: {list(df.columns)}"
        )

    missing = []
    for idx, row in df.iterrows():
        slot = str(row[slot_col]).strip()
        col = f"Chain{slot}_Seq"
        if col not in df.columns:
            missing.append((idx, slot, col))
    if missing:
        idx, slot, col = missing[0]
        raise KeyError(
            f"row {idx} has {slot_col}={slot!r}, which selects column {col!r}, and that "
            f"column is not in the input ({len(missing)} row(s) affected). "
            f"Columns present: {list(df.columns)}"
        )

    df = df.copy()
    df[seq_col] = df.apply(
        lambda row: str(row[f"Chain{str(row[slot_col]).strip()}_Seq"]).strip(), axis=1)

    blank = df[seq_col].map(lambda s: not s)
    if blank.any():
        rows = list(df.index[blank])[:5]
        raise ValueError(
            f"{int(blank.sum())} row(s) resolved to an EMPTY sequence, e.g. {rows}. "
            f"The {slot_col} column selects a Chain<X>_Seq column that exists but is "
            f"blank for these rows; training on an empty sequence is not a thing we do "
            f"quietly."
        )
    return df
