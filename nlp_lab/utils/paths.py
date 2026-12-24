"""Shared storage locations for NLP Lab."""
import os
from pathlib import Path

# H:/NLP_cache is used where it exists; other machines get a per-user folder.
_DEFAULT_ROOT = "H:/NLP_cache" if Path("H:/NLP_cache").is_dir() else "~/.cache/nlp_lab"
CACHE_ROOT = Path(
    os.environ.get("NLP_CACHE_ROOT") or os.environ.get("LANE_CACHE_ROOT") or _DEFAULT_ROOT
).expanduser().resolve()
DATASETS_DIR = CACHE_ROOT / "datasets"
RESULTS_DIR = CACHE_ROOT / "results"


def configure_cache():
    for variable, location in {
        "HF_HOME": CACHE_ROOT / "huggingface",
        "HF_HUB_CACHE": CACHE_ROOT / "huggingface" / "hub",
        "TORCH_HOME": CACHE_ROOT / "torch",
        "GRADIO_TEMP_DIR": CACHE_ROOT / "temp" / "gradio",
    }.items():
        os.environ.setdefault(variable, str(location))
