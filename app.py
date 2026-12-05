"""
LANE Lab - Main entry point.
"""
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

# Set up cache directories
import os
os.environ.setdefault("HF_HOME", "H:/Lane_cache/huggingface")
os.environ.setdefault("HF_HUB_CACHE", "H:/Lane_cache/huggingface/hub")
os.environ.setdefault("TORCH_HOME", "H:/Lane_cache/torch")

from lane_lab.ui.app import build_ui

if __name__ == "__main__":
    demo, state, components = build_ui()
    demo.queue().launch(server_port=7860, share=False)