"""Print the Markdown audit for the seven prepared datasets."""
import gc
import sys
from numbers import Real
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lane_lab.data.audit import audit_splits
from lane_lab.data.datasets import get_dataset_info, load_dataset_splits

DATASETS = {
    "sst5": "Five ordered sentiment categories from very negative to very positive.",
    "goemotions": "Fine-grained emotion classification on the prepared single-label subset.",
    "yelp": "Five business-review ratings. The current cache has 650,000 training rows.",
    "yahoo": (
        "Ten question topics. The current adapter combines the title and body. "
        "The earlier body-only adapter produced 631,655 blank training inputs and 27,106 blank test inputs. "
        "Combining title and body filled every blank. Including the best answer recovered zero additional rows."
    ),
    "dbpedia": "Fourteen ontology categories. This extends the local inventory beyond the paper's benchmarks.",
    "imdb": "Binary film-review sentiment. This extends the local inventory beyond the paper's benchmarks.",
    "agnews": "Four news topics. This extends the local inventory beyond the paper's benchmarks.",
}


def report_dataset(key, description):
    info = get_dataset_info(key)
    splits = load_dataset_splits(key)
    audit = audit_splits(splits)
    summary = audit["Split summary"].set_index("Split")
    labels = audit["Label counts"]
    repeated = audit["Repeated text"]

    print(f"## {info.name}\n\n{description}\n")
    print("| Split | Rows | Blank text | Missing label | Labels present | Mean words | Median | 95th percentile |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for split, frame in splits.items():
        length = frame["text"].fillna("").astype(str).str.count(r"\S+")
        row = summary.loc[split]
        print(f"| {split} | {len(frame):,} | {row.Blank:,} | {row.Missing_labels:,} | "
              f"{frame.label.nunique()} | {length.mean():.2f} | {length.median():g} | "
              f"{length.quantile(.95):g} |")

    print(f"\n**Text quality.** {len(repeated):,} repeated keys cover {repeated.Rows.sum():,} rows. "
          f"{repeated.Splits.gt(1).sum():,} keys appear across splits, and "
          f"{repeated.Labels.gt(1).sum():,} keys have conflicting labels.\n")
    counts = labels.pivot(index="label", columns="Split", values="Rows").fillna(0)
    headers = " | ".join(splits)
    print(f"| Label | {headers} |")
    print("|---|" + "---:|" * len(splits))
    for label, values in counts.iterrows():
        if isinstance(label, Real) and label == label and 0 <= label < len(info.class_names or ()):
            name = f"{int(label)} {info.class_names[int(label)]}"
        else:
            name = str(label)
        cells = [f"{values[split]:,.0f} ({values[split] / len(splits[split]):.1%})" for split in splits]
        print("| " + " | ".join([name, *cells]) + " |")
    print()


def main():
    print("# Dataset analysis of the seven cached benchmarks\n")
    print("This inventory profiles the current prepared splits in the LANE cache. "
          "It reports loaded rows and labels before model fitting or synthetic label corruption. "
          "See the [main report](REPORT.md) for experiments and paper alignment.\n")
    print("Lengths count whitespace-delimited units, including punctuation attached to a word. "
          "Duplicate diagnostics use nonblank normalized text keys with Unicode NFKC, case folding "
          "and whitespace collapse. Conflicts and overlap count keys, and a key can appear in both. "
          "Label percentages use the entire supplied split as denominator. "
          "The audit reports counts and publishes no example text.\n")
    for key, description in DATASETS.items():
        report_dataset(key, description)
        gc.collect()


if __name__ == "__main__":
    main()
