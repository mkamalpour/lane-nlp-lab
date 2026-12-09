"""Split-aware text dataset diagnostics."""
import pandas as pd


def audit_splits(splits):
    """Summarize text quality and overlap across the supplied splits."""
    data = pd.concat({name: frame[["text", "label"]] for name, frame in splits.items()},
                     names=["Split"]).reset_index(level=0)
    text = data.pop("text").fillna("").astype(str)
    data["Key"] = text.str.normalize("NFKC").str.casefold().str.replace(r"\s+", " ", regex=True).str.strip()
    data["Blank"] = data["Key"].eq("")
    data["Words"] = data["Key"].str.count(" ") + (~data["Blank"]).astype(int)
    data["Missing label"] = data["label"].isna()
    summary = data.groupby("Split").agg(
        Rows=("Key", "size"), Blank=("Blank", "sum"),
        Missing_labels=("Missing label", "sum"), Median_words=("Words", "median"),
    )
    labels = data.groupby(["Split", "label"], dropna=False).size().reset_index(name="Rows")
    repeated = data.loc[~data["Blank"] & data["Key"].duplicated(keep=False)]
    groups = repeated.groupby("Key").agg(
        Rows=("Key", "size"), Splits=("Split", "nunique"), Labels=("label", "nunique"),
    )
    return {
        "Split summary": summary.reset_index(),
        "Label counts": labels,
        "Repeated text": groups.reset_index(),
    }
