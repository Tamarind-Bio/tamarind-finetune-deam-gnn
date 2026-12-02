#!/bin/bash
# Runs under set -u: every declared input read here needs a ${VAR:-default} fallback (train.py reads them itself).
# The same script serves training and prediction: the SDK reads TAMARIND_MODE=predict and @tm.training_run then
# serves the model instead of training one.
set -euo pipefail
cd /app
python train.py
