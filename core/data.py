"""Data loading: SST-5 zip, GoEmotions zip, custom CSV, synthetic demo."""
import io
import hashlib
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd

SST5_NAMES = ["very negative", "negative", "neutral", "positive", "very positive"]
GOEMO_NAMES = ["admiration", "amusement", "anger", "annoyance", "approval", "caring",
               "confusion", "curiosity", "desire", "disappointment", "disapproval",
               "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief",
               "joy", "love", "nervousness", "optimism", "pride", "realization",
               "relief", "remorse", "sadness", "surprise", "neutral"]
SOURCES = ["Demo (synthetic)", "SST-5 (zip)", "GoEmotions (zip)", "Custom CSV"]
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _read_member(zip_path, prefix, part):
    with zipfile.ZipFile(zip_path) as z:
        hits = []
        for name in z.namelist():
            member = Path(name)
            if prefix and member.parent.name.lower() != prefix.strip("/").lower():
                continue
            if member.stem != part and not member.stem.startswith(part + "-"):
                continue
            if member.suffix.lower() in (".parquet", ".jsonl", ".json", ".csv"):
                hits.append(name)
        if len(hits) != 1:
            raise ValueError(f"Expected one {part} file in {Path(zip_path).name}; found {len(hits)}.")
        name = hits[0]
        raw = z.read(name)
    suffix = Path(name).suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(io.BytesIO(raw), columns=["text", "labels"])
    if suffix == ".csv":
        return pd.read_csv(io.BytesIO(raw))
    return pd.read_json(io.BytesIO(raw), lines=suffix == ".jsonl")


def _clean(df, text_col="text", label_col=None, single_label=False):
    if label_col is None:
        label_col = "label" if "label" in df.columns else "labels"
    if text_col == label_col or text_col not in df or label_col not in df:
        raise ValueError(f"Expected separate text and label columns ({text_col!r}, {label_col!r}).")
    df = df[[text_col, label_col]].dropna().copy()
    df["row_id"] = df.index
    df["text"] = df[text_col].astype(str).str.strip()
    df = df[df["text"] != ""].copy()
    if single_label:
        df = df[df[label_col].map(lambda value: isinstance(value, (list, tuple, np.ndarray)) and len(value) == 1)].copy()
        df["label"] = df[label_col].apply(lambda l: int(l[0]))
    else:
        df["label"] = df[label_col].astype(str).str.strip()
        df = df[df["label"] != ""]
    return df[["row_id", "text", "label"]].reset_index(drop=True)


def _custom_splits(df, seed):
    # Reserve one row per class for training before sampling the remaining rows.
    shuffled = df.sample(frac=1, random_state=seed)
    required = shuffled.drop_duplicates("label").index
    remaining = shuffled.drop(index=required)
    n_eval = min(max(1, round(len(df) * .15)), len(remaining) // 2)
    if n_eval == 0:
        raise ValueError("The CSV needs at least two rows beyond one training row per class.")
    return {"train": shuffled.drop(index=remaining.index[:2 * n_eval]),
            "val": remaining.iloc[:n_eval], "test": remaining.iloc[n_eval:2 * n_eval]}


def make_demo(seed=0, n_train=1500, n_eval=300, k=5):
    rng = np.random.default_rng(seed)
    shared = [f"s{i}" for i in range(60)]
    cls_words = [[f"c{c}_{i}" for i in range(15)] for c in range(k)]

    def gen(n):
        rows = []
        for _ in range(n):
            c = int(rng.integers(0, k))
            toks = []
            for _ in range(12):
                r = rng.random()
                if r < 0.30:
                    toks.append(rng.choice(cls_words[c]))
                elif r < 0.40:  # neighbouring class words -> ordinal confusion
                    nb = min(k - 1, max(0, c + int(rng.choice([-1, 1]))))
                    toks.append(rng.choice(cls_words[nb]))
                else:
                    toks.append(rng.choice(shared))
            rows.append((" ".join(toks), c))
        return pd.DataFrame(rows, columns=["text", "label"])
    return {"train": gen(n_train), "val": gen(n_eval), "test": gen(n_eval)}


def load_data(source, path=None, max_train=None, max_eval=None, seed=0,
              text_col="text", label_col="label"):
    if any(v is not None and v < 0 for v in (max_train, max_eval)) or not 0 <= seed < 2**32:
        raise ValueError("Use nonnegative limits and a seed between 0 and 4294967295.")
    names, mode = None, "centroid"
    source_hash = None
    basename = {"SST-5 (zip)": "SST-5.zip", "GoEmotions (zip)": "go_emotions.zip"}.get(source)
    if basename and not path:
        paths = [PROJECT_ROOT / "data" / basename, PROJECT_ROOT / basename]
        path = next((candidate for candidate in paths if candidate.is_file()), None)
        if path is None:
            raise ValueError(f"Choose {basename} or place it in the project's data folder.")
    if path and source != "Demo (synthetic)":
        with Path(path).open("rb") as stream:
            source_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    if source == "Demo (synthetic)":
        frames, mode = make_demo(seed), "ordinal"
        names = [f"Class {i}" for i in range(5)]
    elif source == "SST-5 (zip)":
        frames = {s: _clean(_read_member(path, "", part))
                  for s, part in [("train", "train"), ("val", "dev"), ("test", "test")]}
        names, mode = SST5_NAMES, "ordinal"
    elif source == "GoEmotions (zip)":
        frames = {s: _clean(_read_member(path, "simplified/", part), single_label=True)
                  for s, part in [("train", "train"), ("val", "validation"), ("test", "test")]}
        names, mode = GOEMO_NAMES, "emotion"
    elif source == "Custom CSV":
        if not path:
            raise ValueError("Upload a CSV (or give a path) with a text and a label column.")
        df = _clean(pd.read_csv(path, dtype=str, keep_default_na=False), text_col, label_col)
        names = sorted(df.label.unique())
        df["label"] = df.label.map({name: i for i, name in enumerate(names)})
        frames = _custom_splits(df, seed)
    else:
        raise ValueError(f"Unknown source {source}")

    original_sizes = {split: len(frame) for split, frame in frames.items()}
    for split, frame in frames.items():
        if frame.empty:
            raise ValueError(f"The {split} split contains no usable rows.")
        if "row_id" not in frame:
            frame = frame.assign(row_id=frame.index)
        numeric = pd.to_numeric(frame.label, errors="coerce")
        if not numeric.isin(range(len(names))).all():
            raise ValueError(f"The {split} split contains labels outside the expected class IDs.")
        frame = frame.assign(label=numeric.astype(int))
        limit = max_train if split == "train" else max_eval
        if limit and limit < len(frame):
            frame = frame.sample(frac=1, random_state=seed)
            if split == "train":
                first = frame.drop_duplicates("label")
                if limit < len(first):
                    raise ValueError(f"Set the train limit to at least {len(first)} to retain every training class.")
                frame = pd.concat([first, frame.drop(index=first.index)]).iloc[:limit]
            else:
                frame = frame.iloc[:limit]
        frames[split] = frame.reset_index(drop=True)
    if frames["train"].label.nunique() < 2:
        raise ValueError("Training needs at least two classes.")
    metadata = {"source_file": basename or ("custom CSV" if path else None), "sha256": source_hash,
                "split_seed": seed, "original_sizes": original_sizes,
                "max_train": max_train, "max_eval": max_eval}
    if source == "Custom CSV":
        metadata.update(text_column=text_col, label_column=label_col)
    return {"name": source, "n_classes": len(names), "names": list(names),
            "mode": mode, "metadata": metadata, **frames}
