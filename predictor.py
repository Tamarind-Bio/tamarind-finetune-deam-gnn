"""Serve a model trained by this tool. Port of the built-in deam-gnn-inference (tamarind-utils @ 902329d6f:
tool_scripts/run-deam-gnn-inference.sh, run_scripts/run_deam_gnn.py `inference`, get_inputs.py `deam_gnn_inference`).

The model is the format_version 2 bundle (`model.pt`: arm, base checkpoint, hparams, weights), the final retrain of the run.
Scoring is the vendored `upstream/predict.py`, run as the built-in runs it (`--sites all` scores every asparagine,
`--sites csv` only each row's own ResNum). The ESM-2 8M backbone is baked in the image. The structure-aware model needs one
structure per MolName; the sequence-only model needs none. Models trained by this tool only.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
import tamarind as tm

import deam_port as dp


@tm.predictor(
    gpu="T4",
    memory="12Gi",
    task="score",
    inputs=[
        {"name": "csvFile", "type": "file", "extension": ["csv"], "required": True, "displayName": "Molecules to score",
         "descr": "CSV of the molecules to score: MolName, Chain and the sequence columns ChainA_Seq..ChainF_Seq (Chain is the letter "
                  "of the column holding the site's sequence). No labels needed. 'Only the rows' own ResNum' also needs ResNum."},
        {"name": "structureFiles", "type": "file", "extension": ["cif", "pdb", "zip"], "list": True, "required": False,
         "displayName": "Structures (.cif/.pdb, or a zip of them)",
         "descr": "Required when the model is the structure-aware one: one structure per MolName in your CSV. Leave empty for a sequence-only model."},
        {"name": "sites", "type": "dropdown", "options": ["all", "csv"], "default": "all", "required": False, "displayName": "Sites to score",
         "descr": "all: score every asparagine (the usual choice). csv: score only the site named by each row's ResNum."},
    ],
    outputs={"prob_deamidation": "number", "predicted_class": "number"},
)
class DeamGnnModel:
    def load(self, artifact_dir):
        import torch

        self.bundle_file = Path(artifact_dir) / "model.pt"
        if not self.bundle_file.is_file():
            raise FileNotFoundError(f"{artifact_dir} holds no model.pt: this is not a model trained by deam-gnn-finetune")
        # The bundle is a pickled dict (code execution allowed on load), as in the built-in; only `arm` is read here.
        self.arm = torch.load(self.bundle_file, map_location="cpu", weights_only=False).get("arm")
        if self.arm not in ("esm", "gnn"):
            raise ValueError(f"model.pt names an unknown arm {self.arm!r}")

    def predict(self, inputs):
        # Non-file inputs arrive in inputs.json; fall back to the environment variable of the same name.
        def field(name: str) -> Any:
            value = inputs.get(name)
            return value if value not in (None, "", []) else os.environ.get(name)

        csv_path = field("csvFile")
        if csv_path and not Path(str(csv_path)).is_file() and Path("/app/inputs", str(csv_path)).is_file():
            csv_path = str(Path("/app/inputs", str(csv_path)))
        if not csv_path or not Path(str(csv_path)).is_file():
            raise dp.InputError("no CSV of molecules to score: set the csvFile input")
        sites = str(field("sites") or "all")
        if sites not in ("all", "csv"):
            raise dp.InputError(f"sites must be 'all' or 'csv', got {sites!r}")

        df = pd.read_csv(csv_path)
        dp.check_sequences(df)
        if note := dp.sequence_override_note(df):
            print(note, flush=True)
        if sites == "csv":
            if "ResNum" not in df.columns:
                raise dp.InputError("Scoring only the CSV's own sites needs a ResNum column. Choose 'Every asparagine' or add ResNum.")
            blank = dp.check_csv_sites(df)  # refuses a ResNum that is not a whole number (predict.py would truncate or crash on it)
            if blank:
                print(f"note: {blank} row(s) have no ResNum and are not scored (sites=csv scores each row's own ResNum)", flush=True)

        with tempfile.TemporaryDirectory(prefix="deam-gnn-predict-") as tmp:
            work = Path(tmp)
            structure_dir = work / "structures"
            if self.arm == "gnn":
                have = dp.stage_structures(dp.file_paths(field("structureFiles")), structure_dir, require=False)
                if not have:
                    raise dp.InputError("This model is the structure-aware one, so it needs structures: upload one structure per MolName in your CSV.")
                dp.require_every_structure(df, have)
            # A sequence-only model never reads a structure (predict.py is not handed the directory): an upload for it, however partial
            # or stale, is ignored instead of being staged and checked against the CSV.
            out_csv = work / "deam_gnn_predictions.csv"
            cmd = [sys.executable, str(dp.UPSTREAM / "predict.py"), "--model", str(self.bundle_file), "--data_file", str(csv_path),
                   "--out", str(out_csv), "--sites", sites]
            if self.arm == "gnn":
                cmd += ["--structure_dir", str(structure_dir)]
            print("+ " + " ".join(cmd), flush=True)
            subprocess.run(cmd, cwd=str(dp.UPSTREAM), env=dp.trainer_env(), check=True)
            if not out_csv.is_file() or out_csv.stat().st_size == 0:
                raise RuntimeError(f"predictions were not written ({out_csv})")
            result = pd.read_csv(out_csv)
        if result.empty:
            raise RuntimeError("no site could be scored (the sites named are outside their sequences or not modelled in the structure)")
        records = result.astype(object).where(result.notna(), None).to_dict("records")
        return records
