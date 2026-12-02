"""Download the ESM-2 8M backbone into a Hugging Face cache laid out as the trainers read it (local_files_only=True).

Same steps as the Dockerfile. Usage: python dev/bake_esm.py <cache dir>, then DEAM_GNN_ESM_CACHE=<cache dir> pytest tests
"""
import os
import pathlib
import sys

from huggingface_hub import snapshot_download

cache = sys.argv[1]
repo, rev = "facebook/esm2_t6_8M_UR50D", "c731040fcd8d73dceaa04b0a8e6329b345b0f5df"
snapshot_download(repo_id=repo, revision=rev, cache_dir=cache,
                  allow_patterns=["config.json", "vocab.txt", "tokenizer_config.json", "special_tokens_map.json", "model.safetensors"])
# the trainers load by name with local_files_only=True, which resolves refs/main: point it at the pinned revision
refs = pathlib.Path(cache) / "models--facebook--esm2_t6_8M_UR50D" / "refs"
refs.mkdir(parents=True, exist_ok=True)
(refs / "main").write_text(rev)
os.environ["HF_HUB_OFFLINE"] = "1"
from transformers import AutoTokenizer, EsmModel

m = EsmModel.from_pretrained(repo, cache_dir=cache, local_files_only=True)
AutoTokenizer.from_pretrained(repo, cache_dir=cache, local_files_only=True)
assert m.config.hidden_size == 320, m.config.hidden_size
print("ESM bake OK, hidden_size", m.config.hidden_size)
