"""Prepare GenSent datasets from local Stanford and SemEval source files."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import pandas as pd


TASKS = {
    "a": ("DOWNLOAD/Subtask_A/twitter-2016test-A.txt", "A", {"negative": 0, "neutral": 1, "positive": 2}),
    "b": ("DOWNLOAD/Subtasks_BD/twitter-2016test-BD.txt", "BD", {"negative": 0, "positive": 1}),
    "c": ("DOWNLOAD/Subtasks_CE/twitter-2016test-CE.txt", "CE", {str(i): i + 2 for i in range(-2, 3)}),
}


def rows(contents):
    return [line.split("\t") for line in contents.splitlines() if line]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", type=Path, required=True, help="NLP cache datasets directory")
    root = parser.parse_args().datasets
    destination = root / "gensent"
    source = destination / "source"
    mirror = source / "semeval-2016-a.tsv"
    by_id = {}
    for fields in rows(mirror.read_text(encoding="utf-8-sig")):
        tweet_id, _, text = fields[:3]
        if tweet_id in by_id and by_id[tweet_id] != text:
            raise ValueError(f"Conflicting mirror texts for tweet {tweet_id}")
        by_id[tweet_id] = text

    frames = {}
    with ZipFile(source / "semeval-train.zip") as archive, ZipFile(source / "semeval-test.zip") as test:
        for task, (member, suffix, labels) in TASKS.items():
            earlier = rows(archive.read(member).decode("utf-8-sig"))
            official = f"SemEval2017-task4-test/SemEval2017-task4-test.subtask-{suffix}.english.txt"
            later = rows(test.read(official).decode("utf-8-sig"))
            label_index = 1 if task == "a" else 2
            frames[f"semeval-2016-{task}"] = [
                (record[0], by_id[record[0]], labels[record[label_index].strip()])
                for record in earlier
            ]
            frames[f"semeval-2017-{task}"] = [
                (record[0], record[label_index + 1], labels[record[label_index].strip()])
                for record in later
            ]

    summary = {}
    for name, records in frames.items():
        frame = pd.DataFrame(records, columns=["tweet_id", "text", "label"])
        frame.to_parquet(destination / f"{name}.parquet", index=False)
        summary[name] = {"rows": len(frame), "labels": frame.label.value_counts().sort_index().to_dict(),
                         "unique_ids": frame.tweet_id.nunique()}

    sst5 = pd.concat([pd.read_parquet(root / "sst_5" / f"{split}.parquet")
                     for split in ("train", "validation", "test")], ignore_index=True)
    binary = sst5.loc[sst5.label.ne(2), ["text", "label"]].copy()
    binary["label"] = binary.label.gt(2).astype(int)
    binary.to_parquet(destination / "sst2-from-sst5.parquet", index=False)
    summary["sst2-from-sst5"] = {"rows": len(binary), "labels": binary.label.value_counts().sort_index().to_dict()}
    summary["semeval_text_mirror_revision"] = (source / "semeval-2016-mirror-revision.txt").read_text(
        encoding="ascii",
    ).strip()
    manifest = json.dumps(summary, indent=2) + "\n"
    (destination / "manifest.json").write_text(manifest, encoding="utf-8")
    print(manifest)


if __name__ == "__main__":
    main()
