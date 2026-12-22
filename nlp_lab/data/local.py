"""Import a local single-label text classification dataset."""

from pathlib import Path

import numpy as np
import pandas as pd


def read_local_table(path):
    """Read a supported local text dataset."""
    if not path:
        raise ValueError("Upload a CSV, JSONL, or Parquet file.")
    suffix = Path(path).suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path, dtype=str, keep_default_na=False)
    if suffix == ".jsonl":
        return pd.read_json(path, lines=True, dtype=False, convert_dates=False)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    raise ValueError("Upload a CSV, JSONL, or Parquet file.")


def load_local_splits(path, text_column, label_column, seed):
    """Return seeded per-class splits and the count of unusable rows."""
    if not text_column or not label_column or text_column == label_column:
        raise ValueError("Enter distinct text and label column names.")
    if seed is None:
        raise ValueError("Enter a split seed.")

    frame = read_local_table(path)
    missing = {text_column, label_column} - set(frame.columns)
    if missing:
        raise ValueError(f"Columns not found: {', '.join(sorted(missing))}.")

    data = frame[[text_column, label_column]].copy()
    data.columns = ["text", "label"]
    if not data["text"].dropna().map(lambda value: isinstance(value, str)).all():
        raise ValueError("Text entries must be strings.")
    if not data["label"].dropna().map(pd.api.types.is_scalar).all():
        raise ValueError("Each document must have one scalar class label.")
    data["text"] = data["text"].astype("string").str.strip()
    data["label"] = data["label"].astype("string").str.strip()
    usable = data.dropna()
    usable = usable[usable["text"].ne("") & usable["label"].ne("")].reset_index(drop=True)
    classes = usable.groupby("label", sort=True).indices
    if len(classes) < 2:
        raise ValueError("Provide at least two classes with usable text.")
    if any(len(indices) < 3 for indices in classes.values()):
        raise ValueError("Each class needs at least three usable rows for train, validation, and test.")

    rng = np.random.default_rng(int(seed))
    rows = {"train": [], "validation": [], "test": []}
    for indices in classes.values():
        shuffled = rng.permutation(indices)
        held_out = max(1, round(0.15 * len(shuffled)))
        rows["test"].extend(shuffled[:held_out])
        rows["validation"].extend(shuffled[held_out:2 * held_out])
        rows["train"].extend(shuffled[2 * held_out:])

    splits = {name: usable.iloc[rng.permutation(indices)].reset_index(drop=True)
              for name, indices in rows.items()}
    return splits, len(frame) - len(usable)
