# Asparagine deamidation finetuning on Tamarind. Public base image only; everything the run needs is baked here, outside /app,
# because the runtime has no network and uploaded source replaces /app.
#
# CUDA 12.4 + Ubuntu 22.04, as the upstream environment.yml pins (pytorch 2.4.1 cuda12.4, the pyg stack at cu124). The -devel
# image, not -runtime: torch_geometric compiles kernels per input shape and needs the toolchain at run time.
FROM nvidia/cuda:12.4.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl build-essential \
    && rm -rf /var/lib/apt/lists/*

# Miniforge (conda-forge), a pinned release.
RUN curl -fsSL https://github.com/conda-forge/miniforge/releases/download/24.11.3-0/Miniforge3-24.11.3-0-Linux-x86_64.sh -o /tmp/mf.sh \
    && bash /tmp/mf.sh -b -p /opt/miniforge3 && rm /tmp/mf.sh

# The environment of the upstream repo (an explicit export with exact build strings; Tamarind removed two lines that cannot be
# built outside AstraZeneca, see the comment at its top). The solve is the expensive layer, so it comes before the source.
COPY environment.yml /opt/deam-gnn-env/environment.yml
RUN /opt/miniforge3/bin/conda env create -f /opt/deam-gnn-env/environment.yml && /opt/miniforge3/bin/conda clean -afy
ENV PATH=/opt/miniforge3/envs/Ab_dev/bin:$PATH

# The SDK from a pinned commit of the public repo (PyPI 0.7.1 lacks tm.log_dataset and @tm.splitter), into the same environment.
RUN pip install --no-cache-dir \
    https://github.com/Tamarind-Bio/tamarind-cli/archive/23aa8b33d5e0af24c53518a4eb9739329696eecf.tar.gz

# torch-scatter / torch-cluster ABI gate: a mismatch imports, prints "undefined symbol ... Disabling its usage" and falls back to a
# stub, which would make the graph network return degenerate output without an error. Fail the build on that.
RUN OUT=$(python -c "import torch_scatter, torch_cluster, torch_geometric; print('imported')" 2>&1); RC=$?; \
    if printf '%s' "$OUT" | grep -qi 'undefined symbol'; then echo "FAIL: torch-scatter/cluster ABI mismatch:"; printf '%s\n' "$OUT"; exit 1; \
    elif [ "$RC" -ne 0 ]; then echo "FAIL: the geometric imports did not run (rc=$RC):"; printf '%s\n' "$OUT"; exit 1; \
    else echo "OK: torch_scatter / torch_cluster / torch_geometric import clean"; fi

# ESM-2 8M (the backbone of both arms, MIT) from the public Hugging Face repo at a pinned revision, in the cache layout the
# trainers read with local_files_only=True (refs/main is pointed at the pinned revision). The repo is now biohub/esm2_t6_8M_UR50D;
# the Hub redirects the old name.
ENV DEAM_GNN_ESM_CACHE=/opt/deam-gnn/esm_models
RUN python -c "import pathlib; \
from huggingface_hub import snapshot_download; \
c='/opt/deam-gnn/esm_models'; r='c731040fcd8d73dceaa04b0a8e6329b345b0f5df'; \
snapshot_download(repo_id='facebook/esm2_t6_8M_UR50D', revision=r, cache_dir=c, \
allow_patterns=['config.json', 'vocab.txt', 'tokenizer_config.json', 'special_tokens_map.json', 'model.safetensors']); \
refs = pathlib.Path(c) / 'models--facebook--esm2_t6_8M_UR50D' / 'refs'; refs.mkdir(parents=True, exist_ok=True); (refs / 'main').write_text(r)"

# Offline from here on, so a missed bake is a loud build error and not a silent re-download in the no-network pod. Prove it.
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
RUN python -c "from transformers import EsmModel, AutoTokenizer; \
c='/opt/deam-gnn/esm_models'; k='facebook/esm2_t6_8M_UR50D'; \
m=EsmModel.from_pretrained(k, cache_dir=c, local_files_only=True); AutoTokenizer.from_pretrained(k, cache_dir=c, local_files_only=True); \
assert m.config.hidden_size == 320; print('ESM bake OK')"

WORKDIR /app
COPY . /app

# The entry points import (numpy 2 with xgboost 1.7.6 is the combination that would otherwise first fail in a customer job).
RUN cd /app/upstream && python -c "import ESM_deamidation, Deamid_GNN, predict, xgboost, numpy; print('entry points import OK, numpy', numpy.__version__, 'xgboost', xgboost.__version__)"
