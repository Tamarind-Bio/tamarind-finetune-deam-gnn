#!/usr/bin/env python3
# Vendored from Shafayat115/Deam_GNN (Apache-2.0; licence in LICENSE.md) as a Tamarind-patched copy; unchanged here.
"""The one place that converts a RESIDUE index into a TOKEN index.

WHY THIS EXISTS. Every index bug found in this codebase so far is the same shape:
an index computed in one coordinate system and used in another, with no error.
Three instances, all measured:

  - the CSV `Chain` letter used as an author chain id (it is a column slot index)
  - `ResNum` computed against the DECLARED sequence and applied to a graph built
    from the MODELLED one
  - and this one: `extract_windows_and_labels_with_resnum` computes
    `pos = int(resnum) - 1`, a 0-based RESIDUE index, and the result is used
    directly as `hidden[b, p, :]`, a TOKEN index. ESM-2 emits `<cls>` at token 0,
    so residue i lives at token i+1 and every window was shifted one residue
    toward the N-terminus.

So the offset is not hardcoded here. It is MEASURED against the tokenizer that is
actually loaded, once, by tokenizing a probe sequence and finding where the first
residue lands. A hardcoded +1 would be right for ESM-2 and silently wrong the day
someone swaps the base checkpoint for a model with a different special-token
layout, which is exactly the class of change that looks harmless.

`window_token_indices` is the single entry point. Training and inference must both
call it, or they will disagree about which residue they are talking about and
nothing will say so.
"""

import weakref

# 20 standard residues, long enough that a tokenizer cannot coincidentally align.
_PROBE = "ACDEFGHIKLMNPQRSTVWY"

# WeakKeyDictionary, NOT a dict keyed on id(). CPython reuses an address once an
# object is collected, so an id()-keyed cache can hand a freshly constructed
# tokenizer the offset measured for a dead one. That was a real bug here, caught by
# `scripts/verify_inference_contract.py` when three stub tokenizers with different
# special-token layouts all came back as offset 1. In production the tokenizer is
# long-lived so it would have bitten rarely, which is worse: a silently wrong
# residue offset that only appears under memory pressure.
_CACHE = weakref.WeakKeyDictionary()


def residue_token_offset(tokenizer):
    """Token index of residue 0, measured against THIS tokenizer.

    Raises rather than guessing: a tokenizer whose residues cannot be located is a
    tokenizer we must not silently index into.
    """
    try:
        cached = _CACHE.get(tokenizer)
        cacheable = True
    except TypeError:          # not weak-referenceable; measure every time
        cached, cacheable = None, False
    if cached is not None:
        return cached

    enc = tokenizer(_PROBE, return_tensors=None, add_special_tokens=True)
    ids = enc["input_ids"]
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    while isinstance(ids[0], list):
        ids = ids[0]

    toks = tokenizer.convert_ids_to_tokens(ids)

    offset = None
    for i in range(len(toks) - len(_PROBE) + 1):
        if [str(t).upper().lstrip("Ġ") for t in toks[i:i + len(_PROBE)]] == list(_PROBE):
            offset = i
            break
    if offset is None:
        raise RuntimeError(
            "could not locate the probe sequence in the tokenizer output "
            f"({toks[:6]}...); refusing to guess a residue-to-token offset, because "
            "an off-by-one here scores the wrong residue and reports nothing"
        )

    if cacheable:
        _CACHE[tokenizer] = offset
    return offset


def tokenizer_max_length(seq_max_len, tokenizer):
    """Padding length that can hold `seq_max_len` residues PLUS the special tokens.

    Training passed `max_length=max_len` with `truncation=True`, which is one or two
    tokens short of the longest sequence, so the C-terminal residue of the longest
    input was silently truncated away.
    """
    enc = tokenizer(_PROBE, return_tensors=None, add_special_tokens=True)
    ids = enc["input_ids"]
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    while isinstance(ids[0], list):
        ids = ids[0]
    n_special = len(ids) - len(_PROBE)
    return int(seq_max_len) + n_special


def window_token_indices(seq, residue_idx, window_size, tokenizer):
    """Token indices for a window centred on `residue_idx` (0-based, into `seq`).

    EXACT mirror of the original `make_window_indices` expansion order, which is
    [i, i+1, i-1, i+2, i-2, ...] and NOT sorted. The order is load-bearing under
    `window_pooling="concat"`, where the window is flattened into the MLP input, so
    re-ordering it to something tidier would silently permute the feature vector.
    (The GNN arm's `get_window_indices` sorts, dedups and CLAMPS instead of emitting
    None. The two arms genuinely differ here; each is self-consistent, and this
    helper is the ESM arm's convention.)

    Only the final residue->token shift is new. `None` marks a position off the end
    of the sequence; callers already zero-fill those.
    """
    offset = residue_token_offset(tokenizer)
    n = len(seq)

    out = [residue_idx]
    d = 1
    while len(out) < window_size:
        if len(out) < window_size:
            out.append(residue_idx + d if (residue_idx + d) < n else None)
        if len(out) < window_size:
            out.append(residue_idx - d if (residue_idx - d) >= 0 else None)
        d += 1

    return [None if o is None else o + offset for o in out]
