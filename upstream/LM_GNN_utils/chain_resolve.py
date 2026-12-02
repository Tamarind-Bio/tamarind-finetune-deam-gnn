#!/usr/bin/env python3
# Vendored from Shafayat115/Deam_GNN (Apache-2.0; licence in LICENSE.md) as a Tamarind-patched copy; unchanged here.
"""Resolve a Deam_GNN CSV row's declared sequence to a real structure chain, gap-tolerantly.

WHY THIS EXISTS. The original `process_seq_structure_data_deamid` passed the CSV's
`Chain` letter straight to the structure as a chain id. That letter is an index
into the CSV's own `ChainA_Seq`..`ChainF_Seq` columns, NOT an author chain id, so
the lookup drops exactly the H/L-named antibody Fabs this tool exists to serve
(measured: 2 of the 5 example rows, both of them the antibody structures).

Two things make the naive fixes wrong, and both are measured rather than guessed:

  - An EXACT sequence match fails on a correct chain. 4KAQ chain H is modelled
    from residue 2, so the modelled sequence is the declared one minus its leading
    Q and the longest common prefix is 0. Unresolved termini and internal gaps are
    the norm in crystal structures, so the matcher must align, not compare.

  - A chain can match MORE THAN ONCE. 7V5N matches B and F, 5JXE matches D and G,
    because the asymmetric unit holds duplicate copies. The original code resolved
    that with `random.choice`, which is a reproducibility defect: the same input
    silently yields different coordinates run to run. We REFUSE and report instead,
    and the caller decides.

The returned index map is the other half of the contract: a caller holding a
position in the DECLARED sequence needs the residue object at that position, and
those indices do not agree once the structure has gaps.
"""

import sys

ASN = "ASN"


class ChainResolutionError(Exception):
    """No chain matched, or more than one did. Never resolved by guessing."""


def _aligner():
    """Global aligner with FREE END GAPS, configured portably across biopython versions.

    The end-gap attributes were renamed (`target_end_gap_score` -> `end_insertion_score`,
    `query_end_gap_score` -> `end_deletion_score`). The old names still work but warn,
    and the new ones do not exist on older releases. This code ships inside a tool
    image whose biopython pin is not the laptop's, so set whichever pair exists and
    ASSERT that one of them took: silently failing to free the end gaps would punish
    every unmodelled terminus and reject correct chains, which is precisely the bug
    this resolver exists to fix.
    """
    from Bio.Align import PairwiseAligner

    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 1.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -2.0
    aligner.extend_gap_score = -0.5

    # Probe the CLASS, never the instance: these are properties whose GETTER raises
    # `ValueError: gap scores are different` once open and extend differ, so a
    # `hasattr(aligner, ...)` check blows up on a correctly-configured aligner.
    applied = 0
    for new, old in (("end_insertion_score", "target_end_gap_score"),
                     ("end_deletion_score", "query_end_gap_score")):
        for name in (new, old):
            if not hasattr(type(aligner), name):
                continue
            try:
                setattr(aligner, name, 0.0)
            except (AttributeError, ValueError):
                continue
            applied += 1
            break
    if applied != 2:
        raise RuntimeError(
            "PairwiseAligner exposes neither end-gap attribute naming; refusing to "
            "align with penalised end gaps, which would reject correct chains"
        )
    return aligner


def _modelled(chain):
    """(one-letter sequence, [residue objects]) for the standard residues of a chain."""
    from Bio.PDB.Polypeptide import index_to_one, three_to_index

    seq, residues = "", []
    for res in chain:
        try:
            seq += index_to_one(three_to_index(res.get_resname()))
            residues.append(res)
        except Exception:
            continue  # HETATM, water, anything non-standard
    return seq, residues


def _score(declared, modelled):
    """Fraction of the modelled sequence explained by an alignment to declared.

    PairwiseAligner with a global mode and free end gaps: unresolved termini cost
    nothing, internal gaps are penalised. A correct chain scores near 1.0 even
    when a terminus is missing; an unrelated chain scores far below.
    """
    if not declared or not modelled:
        return 0.0
    aligner = _aligner()
    best = aligner.score(declared, modelled)
    return max(0.0, best / len(modelled))


def resolve_chain(structure, declared_seq, threshold=0.90, on_ambiguous="refuse"):
    """Return (chain_id, index_map) for the chain matching declared_seq.

    index_map maps a 0-based index into declared_seq -> the residue object, and
    omits positions the structure does not resolve.

    `on_ambiguous` governs the duplicate-copies-in-the-asymmetric-unit case, which
    is common (measured on 2 of 5 example structures) and is NOT an error in the
    data:
      "refuse"     -> raise. The default, because a library should not choose for you.
      "first-best" -> highest alignment score, ties broken by lexicographic chain id.

    "first-best" is offered ONLY because it is DETERMINISTIC and reported. It is not
    the same concession as the original `random.choice`, which yields different
    coordinates for the same input run to run; the point of the fix is reproducibility,
    not avoiding a choice.
    """
    if on_ambiguous not in ("refuse", "first-best"):
        raise ValueError(f"on_ambiguous must be refuse|first-best, got {on_ambiguous!r}")

    candidates = []
    for model in structure:
        for chain in model:
            seq, residues = _modelled(chain)
            if not seq:
                continue
            s = _score(declared_seq, seq)
            if s >= threshold:
                candidates.append((chain.id, seq, residues, s))
        break  # first model only; NMR ensembles repeat chain ids per model

    if not candidates:
        best = ""
        for model in structure:
            best = ", ".join(f"{c.id}:{_score(declared_seq, _modelled(c)[0]):.2f}" for c in model)
            break
        raise ChainResolutionError(f"no chain scored >= {threshold} (scores: {best})")
    if len(candidates) > 1:
        ids = ", ".join(f"{c[0]}({c[3]:.2f})" for c in candidates)
        if on_ambiguous == "refuse":
            raise ChainResolutionError(
                f"AMBIGUOUS: {len(candidates)} chains match [{ids}]. Refusing to pick; "
                f"a random.choice here is a reproducibility defect."
            )
        # deterministic: best score first, then lexicographic chain id
        candidates.sort(key=lambda c: (-c[3], str(c[0])))
        print(f"    chain ambiguity [{ids}] resolved deterministically to "
              f"{candidates[0][0]}", file=sys.stderr)

    chain_id, seq, residues, _ = candidates[0]

    alignment = _aligner().align(declared_seq, seq)[0]

    index_map = {}
    for (d0, d1), (m0, m1) in zip(*alignment.aligned):
        for off in range(d1 - d0):
            index_map[d0 + off] = residues[m0 + off]
    return chain_id, index_map


def asn_positions(declared_seq, index_map):
    """0-based positions that are ASN in declared_seq AND resolved in the structure.

    Both halves matter: a site with no coordinates is useless to the GNN arm, and a
    resolved position that is not an asparagine is not a deamidation site at all.
    """
    out = []
    for i, aa in enumerate(declared_seq):
        if aa != "N":
            continue
        res = index_map.get(i)
        if res is not None and res.get_resname() == ASN:
            out.append(i)
    return out


def _selftest():
    """Prove the resolver on the measured cases, including both failure directions."""
    import csv
    import os
    import tempfile
    import urllib.request

    from Bio.PDB import MMCIFParser

    here = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(here, "..", "Data", "example.csv")
    if not os.path.exists(csv_path):
        print("INCONCLUSIVE: Data/example.csv not found", file=sys.stderr)
        return 2
    rows = list(csv.DictReader(open(csv_path)))

    td = tempfile.mkdtemp()

    def cif(pid):
        # Deliberately fetched from RCSB rather than read out of Structure_data/,
        # because two of the five SHIPPED files are the wrong molecules entirely
        # (7VFN and 8QCJ, unrelated bacterial enzymes, where the CSV names the
        # antibody Fabs 7V5N and 8Q6J). The CSV is the correct side.
        p = os.path.join(td, f"{pid}.cif")
        if not os.path.exists(p):
            urllib.request.urlretrieve(f"https://files.rcsb.org/download/{pid}.cif", p)
        return MMCIFParser(QUIET=True).get_structure("s", p)

    # EXPECTED, from the 2026-09-21 measurements: 4G3Y resolves to H (the letter B
    # does not exist), 4KAQ to H (modelled from residue 2, so no exact prefix), and
    # 7V5N / 5JXE are genuinely AMBIGUOUS and must REFUSE.
    expect = {"8Q6J": "B", "4G3Y": "H", "4KAQ": "H", "7V5N": "AMBIGUOUS", "5JXE": "AMBIGUOUS"}

    passed = 0
    for r in rows:
        mol = r["MolName"]
        declared = r[f"Chain{r['Chain'].strip()}_Seq"].strip()
        try:
            cid, imap = resolve_chain(cif(mol), declared)
            got, detail = cid, f"{len(imap)}/{len(declared)} positions resolved"
        except ChainResolutionError as exc:
            got, detail = ("AMBIGUOUS" if "AMBIGUOUS" in str(exc) else "NOMATCH"), str(exc)[:58]
        ok = got == expect[mol]
        passed += ok
        print(f"  {'PASS' if ok else 'FAIL'}  {mol}: expected {expect[mol]:<9} got {got:<9} {detail}")

    # known-NEGATIVE: an unrelated sequence must match nothing, or the threshold is hollow
    try:
        resolve_chain(cif("4G3Y"), "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ")
        print("  FAIL  known-negative: an unrelated sequence RESOLVED")
    except ChainResolutionError:
        print("  PASS  known-negative: unrelated sequence correctly refused")
        passed += 1

    print(f"SELFTEST {passed}/{len(rows) + 1}")
    return 0 if passed == len(rows) + 1 else 1


if __name__ == "__main__":
    sys.exit(_selftest() if "--selftest" in sys.argv else 2)
