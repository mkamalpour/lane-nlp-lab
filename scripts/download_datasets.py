#!/usr/bin/env python
"""Prepare selected datasets in the shared Lane Lab cache."""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lane_lab.data.datasets import ALL_DATASETS, LANE_DATASETS, download_dataset
from lane_lab.utils.paths import DATASETS_DIR


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="*", metavar="DATASET", help="Defaults to sst5 and goemotions.")
    parser.add_argument("--all-lane", action="store_true", help="Prepare every dataset registered for LANE.")
    args = parser.parse_args()
    if args.all_lane and args.datasets:
        parser.error("Choose either specific datasets or --all-lane.")
    selected = args.datasets or ["sst5", "goemotions"]
    names = list(LANE_DATASETS) if args.all_lane else [name.lower() for name in selected]
    unknown = sorted(set(names) - ALL_DATASETS.keys())
    if unknown:
        parser.error(f"Unknown dataset(s): {', '.join(unknown)}. Choose from {', '.join(ALL_DATASETS)}.")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    failures = []
    for name in dict.fromkeys(names):
        try:
            path = download_dataset(name)
        except Exception as exc:
            logging.error("%s could not be prepared: %s", name, exc)
            failures.append(name)
        else:
            print(f"{name}: {path}", flush=True)

    if failures:
        print(f"Unavailable datasets: {', '.join(failures)}", file=sys.stderr)
        return 1
    print(f"Prepared datasets are available under {DATASETS_DIR}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
