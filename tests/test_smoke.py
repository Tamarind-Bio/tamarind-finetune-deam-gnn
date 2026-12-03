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


def _helix_pdb(seq: str, unmodelled: tuple[int, ...] = ()) -> str:
    """Backbone atoms (N, CA, C, O) of an ideal alpha helix: 2.3 A radius, 1.5 A rise, 100 degrees per residue.
    `unmodelled`: 1-based residues left out of the file, as an unresolved loop or terminus is."""
    lines, serial = [], 1
    for i, aa in enumerate(seq, start=1):
        if i in unmodelled:
            continue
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


def _structures_zip(path: Path, unmodelled: dict[str, tuple[int, ...]] | None = None) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        for name, seq in _sequences().items():
            archive.writestr(f"structures/{name}.pdb", _helix_pdb(seq, (unmodelled or {}).get(name, ())))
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
    # (sites, CSV, structures, expected rows). One CSV row per site: "all" scores every asparagine of each row's sequence (3 each),
    # "csv" only the row's own ResNum. The last case is all-site scoring of a CSV with no ResNum against a structure that does not
    # model m1's first asparagine (residues 1-5 unresolved): m1 keeps its other two sites, and a missing site never drops a molecule.
    cases = [("all", env / "train.csv", env / "structures.zip", 3 * 3 * len(MOLECULES)),
             ("csv", env / "train.csv", env / "structures.zip", 3 * len(MOLECULES))]
    if model_type == "structure-gnn":
        scoring = env / "scoring.csv"
        scoring.write_text("MolName,Chain,ChainA_Seq\n" + "".join(f"{name},A,{seq}\n" for name, seq in _sequences().items()))
        cases.append(("all", scoring, _structures_zip(env / "trimmed.zip", {"m1": (1, 2, 3, 4, 5)}), 3 * len(MOLECULES) - 1))
    def predict(sites, table, structures, preds, always=False):
        cmd = [sys.executable, "-m", "tamarind.finetune", "predict", "--predictor", "predictor.py:DeamGnnModel", "--weights", str(weights),
               "--input", f"csvFile={table}", "--input", f"sites={sites}", "--out", str(preds)]
        if always or model_type == "structure-gnn":
            cmd += ["--input", f"structureFiles={structures}"]
        return subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, check=False)

    for n, (sites, table, structures, expected_rows) in enumerate(cases):
        preds = env / f"preds_{sites}_{n}.csv"
        done = predict(sites, table, structures, preds)
        assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
        rows = list(csv.DictReader(preds.open()))
        assert len(rows) == expected_rows, (sites, table.name, len(rows))
        assert all(0.0 <= float(r["prob_deamidation"]) <= 1.0 and r["predicted_class"] in ("0", "1") for r in rows)
        assert {r["Residue"] for r in rows} == {"N"} and {int(r["ResNum"]) for r in rows} == set(N_SITES)
        if table.name == "scoring.csv":
            assert {int(r["ResNum"]) for r in rows if r["MolName"] == "m1"} == {13, 22}
        out[n] = preds

    # Refusals at serving time, against the bundle just trained. (1) sites=csv reads ResNum as a position: 2.5 would score residue 2.
    fractional = env / "fractional.csv"
    fractional.write_text("MolName,Chain,ChainA_Seq,ResNum\n" + "".join(f"{name},A,{seq},{N_SITES[0] + 0.5}\n" for name, seq in _sequences().items()))
    done = predict("csv", fractional, env / "structures.zip", env / "preds_fractional.csv")
    assert done.returncode != 0 and "ResNum that is not a whole number" in done.stdout + done.stderr, done.stdout[-1500:] + done.stderr[-1500:]
    if model_type == "structure-gnn":
        # (2) a chain longer than the longest training sequence (30 residues) cannot go through a graph model sized to it
        long_seq = _sequences()["m1"] + "ACDEFGHIKLMNPQR"
        longer = env / "longer.csv"
        longer.write_text(f"MolName,Chain,ChainA_Seq\nlong1,A,{long_seq}\n")
        with zipfile.ZipFile(env / "longer.zip", "w") as archive:
            archive.writestr("long1.pdb", _helix_pdb(long_seq))
        done = predict("all", longer, env / "longer.zip", env / "preds_longer.csv")
        assert done.returncode != 0 and "long1 (chain A) has 45 residues (limit 30)" in done.stdout + done.stderr, done.stdout[-1500:] + done.stderr[-1500:]

    if model_type != "structure-gnn":
        # A sequence-only model never reads a structure, so an upload for it is ignored: one that covers m1 only (a partial upload the
        # structure-aware model would refuse) and one with no structure in it at all both score every asparagine as without it.
        for name, members in {"partial": {"m1.pdb": _helix_pdb(_sequences()["m1"]), "notes.txt": "not a structure"}, "junk": {"notes.txt": "x"}}.items():
            with zipfile.ZipFile(env / f"{name}.zip", "w") as archive:
                for member, text in members.items():
                    archive.writestr(member, text)
            done = predict("all", env / "train.csv", env / f"{name}.zip", env / f"preds_{name}.csv", always=True)
            assert done.returncode == 0, name + done.stdout[-1500:] + done.stderr[-1500:]
            assert len(list(csv.DictReader((env / f"preds_{name}.csv").open()))) == 3 * 3 * len(MOLECULES), name

    check = subprocess.run(
        [sys.executable, "dev/check_conformance.py", str(run_dir), "--objective", "cv/val_f1_mean:max", "--require-file", "tamarind_sidecar.json",
         "--require-file", "model.pt", "--source", "train.py", "predictor.py", "--predictions", str(out[0]),
         "--columns", "prob_deamidation,predicted_class"],
        capture_output=True, text=True, cwd=ROOT, check=False,
    )
    assert check.returncode == 0, check.stdout + check.stderr


def test_structure_aware_arm(env, monkeypatch):
    _train_and_serve(env, monkeypatch, "structure-gnn", {"gnnArchitecture": "GVP"})


def test_sequence_only_arm_mlp(env, monkeypatch):
    import pandas as pd

    monkeypatch.delenv("structureFiles")
    train_csv = env / "train.csv"  # a `Sequence` column equal to the selected chain's sequence, as upstream's Data_Split.py writes it
    pd.read_csv(train_csv).assign(Sequence=lambda frame: frame["ChainA_Seq"]).to_csv(train_csv, index=False)
    _train_and_serve(env, monkeypatch, "sequence-esm", {"classifier": "mlp"})


def test_sequence_only_arm_xgboost(env, monkeypatch):
    with zipfile.ZipFile(env / "no_structures.zip", "w") as archive:  # ignored by a sequence-only run, not "No .cif or .pdb structures found"
        archive.writestr("notes.txt", "not a structure")
    monkeypatch.setenv("structureFiles", str(env / "no_structures.zip"))
    _train_and_serve(env, monkeypatch, "sequence-esm", {"classifier": "xgboost", "epochs": "3"})


def test_structure_arm_refuses_when_structures_leave_a_fold_empty(env, monkeypatch):
    # m5 and m6 are all of fold 2. Their structures leave out every asparagine, so the loader drops all six rows after the CSV
    # checks have passed; the trainer would reach fold 2 and divide by zero (and fold 0 and 1 would have trained for nothing).
    unmodelled = {name: N_SITES for name in ("m5", "m6")}
    monkeypatch.setenv("structureFiles", str(_structures_zip(env / "gapped.zip", unmodelled)))
    for key, value in {"modelType": "structure-gnn", "epochs": "2", "windowSize": "1", "gnnArchitecture": "GVP"}.items():
        monkeypatch.setenv(key, value)
    import deam_port as dp
    import train

    with pytest.raises(dp.InputError, match="would have no rows to validate on once the rows without a usable structure site"):
        train.main()
    assert not (env / "run" / "checkpoints.jsonl").exists()


def test_structure_arm_ranks_by_the_positive_class_probability(monkeypatch):
    """eval_model's ROC AUC and AUPRC: with two logits the ranking is set by logit[1] - logit[0], not logit[1] alone."""
    from types import SimpleNamespace

    import torch
    from sklearn.metrics import average_precision_score, roc_auc_score
    from torch_geometric.data import Data

    monkeypatch.syspath_prepend(str(ROOT / "upstream"))
    monkeypatch.syspath_prepend(str(ROOT))
    import Deamid_GNN as trainer

    # logit[1] alone puts both positives (1.0, 0.5) below both negatives (3.0, 2.0); the probabilities rank them the other way round
    logits, labels = [[5.0, 3.0], [0.0, 1.0], [-2.0, 0.5], [4.0, 2.0]], [0, 1, 1, 0]
    calls = iter(logits)

    class Model:
        def eval(self):
            return self

        def __call__(self, batch, sample_indices, window_indices):
            return torch.tensor([next(calls)])

    examples = type("Examples", (), {"__len__": lambda self: 4, "__getitem__": lambda self, i: (i, [0], labels[i])})()
    loader = SimpleNamespace(dataset=type("Graphs", (), {"__getitem__": lambda self, i: (Data(x=torch.zeros(1, 1)), 0)})())
    _, _, stats = trainer.eval_model(Model(), loader, examples, torch.device("cpu"), torch.nn.CrossEntropyLoss())
    probability = torch.softmax(torch.tensor(logits), dim=1)[:, 1].numpy()
    assert stats["roc_auc"] == roc_auc_score(labels, probability) == 1.0
    assert stats["auprc"] == average_precision_score(labels, probability) == 1.0
    assert stats["acc"] == 1.0 and stats["f1"] == 1.0  # the argmax decisions (the objective's F1 among them) are untouched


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
        # ResNum must be a whole position inside the row's own 30-residue sequence
        (good.assign(ResNum=0), "not a position in their sequence"),
        (good.assign(ResNum=-4), "not a position in their sequence"),
        (good.assign(ResNum=31), "not a position in their sequence"),
        (good.assign(ResNum=4.5), "not a position in their sequence"),
        (good.assign(ResNum=float("nan")), "not a position in their sequence"),
        (good.assign(ResNum="x"), "not a position in their sequence"),
        # fold 0 holds every class-1 row, so the other folds' training rows are all class 0 when it is held out
        (good.assign(Rate_cut_2=(good["win_1_cut_2_ClusterID"] == 0).astype(int)), "would train on a single class"),
    ]:
        with pytest.raises(dp.InputError, match=message):
            dp.validate_training_csv(frame, "2", "structure-gnn")
    with pytest.raises(dp.InputError, match="Label threshold"):
        dp.parse_cutoff("3")
    # sites=csv (serving) reads ResNum as a position: a fraction would be truncated onto another residue, text crashes predict.py
    for value in (2.5, "x", float("inf")):
        with pytest.raises(dp.InputError, match="not a whole number"):
            dp.check_csv_sites(good.assign(ResNum=value))
    assert dp.check_csv_sites(good) == 0
    assert dp.check_csv_sites(good.assign(ResNum=[float("nan")] + [4] * 23)) == 1  # a blank row is counted, not refused
    assert dp.check_csv_sites(good.assign(ResNum=[0, -3, 31] + [4] * 21)) == 0  # outside the sequence: predict.py skips it with a warning
    # the structure arm trains on the rows whose structure resolves: {row index: residues modelled}. m5 and m6 are fold 2 (rows 12-17),
    # m7 and m8 the test rows (18-23); every declared sequence is 30 residues
    every = {i: 30 for i in good.index}
    dp.check_resolved_rows(good, "2", "structure-gnn", every)
    class_1_only_in_m1_m3 = good.assign(Rate_cut_2=good["MolName"].isin(["m1", "m3"]).astype(int))
    dp.validate_training_csv(class_1_only_in_m1_m3, "2", "structure-gnn")  # passes on the CSV as submitted ...
    longer_test_sequence = good.assign(ChainA_Seq=good["ChainA_Seq"].where(good["MolName"] != "m7", good["ChainA_Seq"] + "AAAAA"))
    for frame, resolved, message in [
        # ... and fails once m1's rows are dropped: fold 1 then trains on class 0 only
        (class_1_only_in_m1_m3, {i: n for i, n in every.items() if i > 2}, "fold 1 would train on a single class once the rows without"),
        (good, {i: n for i, n in every.items() if not 12 <= i <= 17}, "would have no rows to validate on.*6 of 24 CSV row.*CSV line 14, MolName 'm5'"),
        (good, {i: n for i, n in every.items() if i < 18}, "None of the is_test = 1 rows has a usable structure site"),
        (good, {**every, 0: 31}, r"m1 \(CSV line 2\) has 31 residues \(limit 30\)"),
        # a training row is limited by the longest training sequence (30), a test row by the longest of all (35, m7's)
        (longer_test_sequence, {**every, 0: 31}, r"has 31 residues \(limit 30\)"),
        (longer_test_sequence, {**every, 18: 36}, r"m7 \(CSV line 20\) has 36 residues \(limit 35\)"),
    ]:
        with pytest.raises(dp.InputError, match=message):
            dp.check_resolved_rows(frame, "2", "structure-gnn", resolved)
    dp.check_resolved_rows(longer_test_sequence, "2", "structure-gnn", {**every, 18: 35})
    # a `Sequence` column is what the trainers read instead of ChainX_Seq (Data_Split.py writes one): ResNum and the length limit are
    # measured against it, and a blank value crashes both trainers
    with_sequence = good.assign(Sequence=good["ChainA_Seq"])
    assert dp.validate_training_csv(with_sequence, "2", "structure-gnn") == ("Rate_cut_2", "win_1_cut_2_ClusterID")
    assert dp.sequence_override_note(good) == dp.sequence_override_note(with_sequence) == ""
    with pytest.raises(dp.InputError, match="not a position in their sequence"):  # ResNum 13 and 22 lie past the end of 12 residues
        dp.validate_training_csv(good.assign(Sequence=good["ChainA_Seq"].str[:12]), "2", "structure-gnn")
    for blank in (float("nan"), "  "):
        with pytest.raises(dp.InputError, match="no sequence in the 'Sequence' column, first at CSV line 2"):
            dp.validate_training_csv(good.assign(Sequence=blank), "2", "structure-gnn")
    shorter = good.assign(Sequence=good["ChainA_Seq"].str[:25])  # ResNum 22 is still inside it
    dp.validate_training_csv(shorter, "2", "structure-gnn")
    assert "24 row(s) have a 'Sequence' that differs" in dp.sequence_override_note(shorter)
    with pytest.raises(dp.InputError, match=r"m1 \(CSV line 2\) has 30 residues \(limit 25\)"):
        dp.check_resolved_rows(shorter, "2", "structure-gnn", every)
    one_molecule = good[good["MolName"] == "m1"]
    for have, frame, message in [
        ({"m1": {"m1"}}, good, "No structure was uploaded"),
        ({"m1": {"m1_a", "m1_b"}}, one_molecule, "claimed by more than one structure file: 'm1' <- m1_a, m1_b"),
        ({"m1": {"m1"}, "m2": {"m2", "m2_b"}, **{k: {k} for k in MOLECULES[2:]}}, good, "claimed by more than one"),
    ]:
        with pytest.raises(dp.InputError, match=message):
            dp.require_every_structure(frame, have)
    dp.require_every_structure(one_molecule, {"m1": {"m1"}})  # one file per key passes, however many variants it serves
    dp.require_every_structure(one_molecule.assign(MolName="m1_variant"), {"m1": {"m1"}})
    dp.require_every_structure(one_molecule, {"m1": {"m1"}, "other_unused": {"x", "y"}})  # a clash among files no row uses is not one
    # a zip member never decides where its file lands
    evil = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil, "w") as archive:
        archive.writestr("../../escape.pdb", _helix_pdb("ACDEFGH"))
        archive.writestr("ok/m1.pdb", io.StringIO(_helix_pdb("ACDEFGH")).read())
    have = dp.stage_structures([evil], tmp_path / "structs", require=True)
    assert have == {"m1": {"m1"}, "escape": {"escape"}} and not (tmp_path.parent / "escape.pdb").exists()
    # two differently named files for one key are visible to the check: m1_a.pdb and m1_b.pdb both map to "m1"
    pair = tmp_path / "pair.zip"
    with zipfile.ZipFile(pair, "w") as archive:
        archive.writestr("m1_a.pdb", _helix_pdb("ACDEFGH"))
        archive.writestr("m1_b.cif", _helix_pdb("ACDEFGH"))
    clash = dp.stage_structures([pair], tmp_path / "pair", require=True)
    assert clash == {"m1": {"m1_a", "m1_b"}}
    with pytest.raises(dp.InputError, match="claimed by more than one"):
        dp.require_every_structure(one_molecule, clash)
    # the layout is flat, so two uploads that flatten to one file name would overwrite one another: refused, naming both
    twin = tmp_path / "twin.zip"
    with zipfile.ZipFile(twin, "w") as archive:
        archive.writestr("batch1/m1.pdb", _helix_pdb("ACDEFGH"))
        archive.writestr("batch2/m1.pdb", _helix_pdb("ACDEFGHK"))
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "m1.pdb").write_text(_helix_pdb("ACDEFGH"))
    for uploads, origins in [
        ([twin], "'batch1/m1.pdb' in twin.zip and 'batch2/m1.pdb' in twin.zip"),
        ([tmp_path / "a" / "m1.pdb", tmp_path / "b" / "m1.pdb"], f"'{tmp_path / 'a' / 'm1.pdb'}' and '{tmp_path / 'b' / 'm1.pdb'}'"),
        ([tmp_path / "a" / "m1.pdb", pair, twin], f"'{tmp_path / 'a' / 'm1.pdb'}' and 'batch1/m1.pdb' in twin.zip"),
    ]:
        with pytest.raises(dp.InputError, match=r"would both be saved as 'm1\.pdb': " + origins.replace("(", r"\(").replace(")", r"\)")):
            dp.stage_structures(uploads, tmp_path / "twins", require=True)
    assert dp.stage_structures([tmp_path / "a" / "m1.pdb", pair], tmp_path / "twins", require=True)  # different names, same folder: fine
