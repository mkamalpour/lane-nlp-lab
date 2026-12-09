"""
LANE Lab - Main entry point.
"""
from lane_lab.utils.paths import configure_cache

if __name__ == "__main__":
    configure_cache()
    from lane_lab.ui.app import build_ui

    demo, _, _ = build_ui()
    demo.queue().launch(server_name="127.0.0.1", server_port=7860, share=False)
