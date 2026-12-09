"""Shared storage locations for LANE Lab."""
import os
from pathlib import Path

CACHE_ROOT = Path(os.environ.get("LANE_CACHE_ROOT", "H:/Lane_cache")).expanduser().resolve()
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
