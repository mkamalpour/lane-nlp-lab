"""Summarize saved assignment trials in the project Markdown report."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .paper import REFERENCE

ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = ROOT / "LANE_ASSIGNMENT_REPORT.md"
EVIDENCE_PATH = ROOT / "LANE_ASSIGNMENT_EVIDENCE.md"
DATASETS = ("SST-5 (zip)", "GoEmotions (zip)")
SUITES = {
    "classic": ("TF-IDF course classifiers", "Full splits", 90),
    "classic-extra": ("Additional TF-IDF classifiers", "Full splits", 90),
    "classic-quick": ("Fixed-model TF-IDF supplement", "Full splits", 6),
    "classic-shuffle": ("TF-IDF paper-style shuffle", "Full splits", 18),
    "bow": ("Bag-of-words comparisons", "Full splits", 100),
    "wheel": ("GoEmotions wheel comparisons", "Full splits", 15),
    "bert": ("BERT pilot", "Subset", 3),
    "bert-full": ("BERT fine-tuning comparisons", "Full splits", 45),
}
SCORES = ["acc", "macro_f1", "weighted_f1"]
UPDATE_START = "<!-- saved-runs-start -->"
UPDATE_END = "<!-- saved-runs-end -->"
LANE = "LANE (local adaptation)"
SIGMOID = "LANE + sigmoid weights [idea]"
NO_CONTRASTIVE = "LANE without contrastive loss [idea]"


def read_suite(name):
    directory = ROOT / "results"
    sources = [directory / f"assignment-{name}.jsonl", *sorted(directory.glob(f"assignment-{name}.part-*.jsonl"))]
    records = {}
    for source in sources:
        if source.is_file():
            with source.open(encoding="utf-8") as file:
                for line in file:
                    if line.endswith("\n"):
                        row = json.loads(line)
                        records.setdefault(tuple(row["key"]), row)
    return list(records.values())


def progress_rows(snapshots=None):
    for suite, (label, scope, expected) in SUITES.items():
        counts = dict.fromkeys(DATASETS[1:] if suite in ("wheel", "classic-quick") else DATASETS, 0)
        for item in read_suite(suite) if snapshots is None else snapshots[suite]:
            dataset = item["key"][0]
            if dataset in counts:
                counts[dataset] += len(item["runs"]) if "runs" in item else 1
        for dataset, count in counts.items():
            yield (pretty(dataset), label, scope, count, expected)


def table(headers, rows):
    def line(cells):
        return "| " + " | ".join(map(str, cells)) + " |"

    return "\n".join([line(headers), line(["---"] * len(headers)), *(line(row) for row in rows)])


def score(values):
    values = pd.Series(values).dropna() * 100
    return f"{values.mean():.2f} ± {values.std():.2f}" if len(values) > 1 else f"{values.iloc[0]:.2f}"


def pretty(dataset):
    return dataset.removesuffix(" (zip)")


def summary_rows(frame, method):
    group = frame.groupby(["dataset", "noise", "rate", method], sort=True)
    for (dataset, noise, rate, name), part in group:
        yield (pretty(dataset), noise, f"{rate:.0%}", f"{part.realised_rate.mean():.1%}", name, len(part),
               *(score(part[metric]) for metric in SCORES))


def course_curve(frame, dataset):
    subset = frame[(frame.dataset == dataset) & (frame.noise == "symmetric")]
    means = subset.groupby(["model", "rate"]).macro_f1.mean().unstack()
    if set(means.columns) != {0, .1, .2, .4} or means.isna().any().any():
        return ""
    names = ", ".join(means.index)
    lines = "\n".join(f"    line [{', '.join(f'{v * 100:.2f}' for v in curve)}]" for curve in means.values)
    return (f"**{pretty(dataset)} symmetric-noise curves.** Lines are in this order: {names}.\n\n"
            f'```mermaid\nxychart-beta\n    x-axis ["0%", "10%", "20%", "40%"]\n'
            f'    y-axis "Macro-F1 (%)" 0 --> 100\n{lines}\n```')


def classic_paper_rows(frame):
    shuffled = frame[frame.noise == "paper_shuffle"]
    for (dataset, rate), part in shuffled.groupby(["dataset", "rate"]):
        means = part.groupby("model").val_macro_f1.mean()
        model = means.idxmax()
        metric_name, metric, published = REFERENCE[dataset]
        _, (mean, deviation) = published[rate]
        values = part.loc[part.model == model, metric]
        yield (pretty(dataset), f"{rate:.0%}", model, metric_name, score(values),
               f"{mean:.1f} ± {deviation:.1f}", f"{100 * values.mean() - mean:+.2f}")


def neural_frame(records):
    rows = []
    for row in records:
        dataset, noise, rate, seed, method = row["key"]
        rows.append({"dataset": dataset, "noise": noise, "rate": rate, "seed": seed, "method": method,
                     "realised_rate": row["realised"],
                     **{metric: row["metrics"]["test_" + metric] for metric in SCORES}})
    return pd.DataFrame(rows)


def paired_rows(frame, method):
    for (dataset, noise, rate), part in frame.groupby(["dataset", "noise", "rate"]):
        primary = "acc" if dataset.startswith("SST") else "weighted_f1"
        pairs = part.pivot(index="seed", columns="method", values=primary)
        if LANE not in pairs or method not in pairs:
            continue
        delta = (pairs[method] - pairs[LANE]).dropna()
        if len(delta):
            yield (pretty(dataset), noise, f"{rate:.0%}", primary, len(delta), score(delta),
                   f"{int((delta > 1e-10).sum())}/{len(delta)}")


def diagnostics(records):
    rows = []
    for dataset in sorted({record["key"][0] for record in records}):
        selected = [record for record in records if record["key"][:3] == [dataset, "paper_shuffle", .2]
                    and record["key"][-1] == LANE]
        if not selected:
            continue
        weight_bins = np.array([[r["weights"]["changed"], r["weights"]["unchanged"]] for r in selected]).sum(0)
        matrix = np.array([r["confusion"] for r in selected]).sum(0)
        errors = matrix.copy()
        np.fill_diagonal(errors, 0)
        labels = selected[0]["labels"]
        mistakes = []
        for index in np.argsort(errors.ravel())[-3:][::-1]:
            actual, predicted = np.unravel_index(index, errors.shape)
            mistakes.append(f"{labels[actual]} → {labels[predicted]} ({errors[actual, predicted]})")
        below_tenth = weight_bins[:, 0] / weight_bins.sum(1)
        rows.append((pretty(dataset), len(selected), score([r["auc"] for r in selected]),
                     score([r["precision_at_5pct"] for r in selected]), f"{below_tenth[0]:.1%}",
                     f"{below_tenth[1]:.1%}", ", ".join(mistakes)))
    return rows


def published_rows(frame):
    models = frame[(frame.noise == "paper_shuffle") & (frame.method.isin([LANE, SIGMOID]))]
    for (dataset, rate, method), part in models.groupby(["dataset", "rate", "method"]):
        metric_name, metric, published = REFERENCE[dataset]
        _, (mean, deviation) = published[rate]
        delta = 100 * part[metric].mean() - mean
        yield (pretty(dataset), f"{rate:.0%}", method, metric_name, score(part[metric]),
               f"{mean:.1f} ± {deviation:.1f}", f"{delta:+.2f}")


def rare_emotion_rows(records):
    selected = [record for record in records if record["key"][:3] == ["GoEmotions (zip)", "paper_shuffle", .2]]
    gaussian = {r["key"][3]: r for r in selected if r["key"][-1] == LANE}
    sigmoid = {r["key"][3]: r for r in selected if r["key"][-1] == SIGMOID}
    seeds = sorted(gaussian.keys() & sigmoid.keys())
    if not seeds:
        return []
    labels = gaussian[seeds[0]]["labels"]
    gauss_matrix = np.array([gaussian[seed]["confusion"] for seed in seeds]).sum(0)
    sigmoid_matrix = np.array([sigmoid[seed]["confusion"] for seed in seeds]).sum(0)
    support = gauss_matrix.sum(1)
    rows = []
    for index in np.argsort(support):
        if not support[index]:
            continue
        g_recall = gauss_matrix[index, index] / support[index]
        s_recall = sigmoid_matrix[index, index] / support[index]
        g_f1 = 2 * gauss_matrix[index, index] / (support[index] + gauss_matrix[:, index].sum())
        s_f1 = 2 * sigmoid_matrix[index, index] / (support[index] + sigmoid_matrix[:, index].sum())
        rows.append((labels[index], int(support[index]), f"{g_recall:.1%}", f"{s_recall:.1%}",
                     f"{g_f1:.1%}", f"{s_f1:.1%}"))
        if len(rows) == 8:
            break
    return rows


def write_measurement_block(path, heading, body):
    original = path.read_text(encoding="utf-8") if path.exists() else f"# {heading}\n"
    block = "\n\n".join([UPDATE_START, f"## {heading}", *body, UPDATE_END])
    before, marker, after = original.partition(UPDATE_START)
    if marker:
        _, end_marker, suffix = after.partition(UPDATE_END)
        if not end_marker:
            raise ValueError(f"Unclosed saved-runs block in {path}")
    else:
        suffix = ""
    updated = before.rstrip() + "\n\n" + block + suffix.rstrip() + "\n"
    if updated != original:
        temporary = path.with_suffix(".md.tmp")
        temporary.write_text(updated, encoding="utf-8")
        temporary.replace(path)


def write_report():
    snapshots = {name: read_suite(name) for name in SUITES}
    if not any(snapshots.values()):
        print(f"{REPORT_PATH} (no saved suite results to add)")
        return
    progress = list(progress_rows(snapshots))
    summary = table(["Dataset", "Experiment", "Data coverage", "Saved", "Planned"],
                    [row for row in progress if row[3]])
    highlights = []
    for suite in ("bow", "wheel", "bert", "bert-full"):
        if snapshots[suite]:
            frame = neural_frame(snapshots[suite])
            rows = summary_rows(frame.loc[(frame.rate == .2) & frame.method.isin([LANE, SIGMOID])], "method")
            for dataset, noise, _, _, method, count, accuracy, _, weighted_f1 in rows:
                highlights.append((suite, dataset, noise, method, count, accuracy, weighted_f1))
    compact = ["Counts below describe the locally saved checkpoints.",
               summary, "[Detailed tables and diagnostics](LANE_ASSIGNMENT_EVIDENCE.md#saved-run-evidence)."]
    if highlights:
        compact.insert(2, table(["Suite", "Dataset", "20% noise type", "Method", "Runs",
                                 "Accuracy (%)", "Weighted F1 (%)"], highlights))
    sections = ["Scores are percentages. Cells show mean ± sample SD when multiple seeds completed.",
                table(["Dataset", "Experiment", "Data coverage", "Saved", "Planned"], progress)]
    classic = snapshots["classic"] + snapshots["classic-extra"] + snapshots["classic-shuffle"]
    if classic:
        classic_frame = pd.DataFrame([{"dataset": item["key"][0], **run}
                                      for item in classic for run in item["runs"]])
        sections.extend(["### TF-IDF classifiers",
                         f"{len(classic_frame)} completed fits after hyperparameter selection.",
                         table(["Dataset", "Noise", "Target", "Realized", "Classifier", "Seeds",
                                "Accuracy", "Macro-F1", "Weighted F1"], summary_rows(classic_frame, "model"))])
        sections.extend(course_curve(classic_frame, dataset) for dataset in sorted(classic_frame.dataset.unique()))
        comparisons = list(classic_paper_rows(classic_frame))
        if comparisons:
            sections.extend(["**TF-IDF comparison with published BERT LANE scores.** One local classifier is "
                             "selected per dataset and condition by average validation macro-F1. Gaps summarize "
                             "the reported scores under the respective setups.",
                             table(["Dataset", "Shuffle target", "Validation-selected classifier", "Metric",
                                    "Local", "Paper LANE", "Gap (pp)"], comparisons)])
    if snapshots["classic-quick"]:
        quick = pd.DataFrame([{"dataset": item["key"][0], **run}
                              for item in snapshots["classic-quick"] for run in item["runs"]])
        sections.extend(["### Fast TF-IDF supplement",
                         "Full GoEmotions splits, 20% corruption, one seed and fixed settings. "
                         "The classifier settings are 15 neighbors, depth 10 and 12 trees, respectively.",
                         table(["Dataset", "Noise", "Target", "Realized", "Classifier", "Seeds",
                                "Accuracy", "Macro-F1", "Weighted F1"], summary_rows(quick, "model"))])
    for suite, description in (("bow", "Full-split bag-of-words neural experiments"),
                               ("wheel", "GoEmotions paper-style wheel sensitivity"),
                               ("bert", "BERT subset comparison"),
                               ("bert-full", "Full-split BERT fine-tuning")):
        records = snapshots[suite]
        if not records:
            continue
        frame = neural_frame(records)
        sections.extend([f"### {description}", f"{len(frame)} complete runs.",
                         table(["Dataset", "Noise", "Target", "Realized", "Method", "Seeds",
                                "Accuracy", "Macro-F1", "Weighted F1"], summary_rows(frame, "method"))])
        pairs = list(paired_rows(frame, SIGMOID))
        if pairs:
            sections.extend(["**Sigmoid minus Gaussian on matching seeds.** Positive values favor sigmoid.",
                             table(["Dataset", "Noise", "Target", "Metric", "Pairs", "Difference (pp)", "Wins"],
                                   pairs)])
        no_contrastive = list(paired_rows(frame, NO_CONTRASTIVE))
        if no_contrastive:
            sections.extend(["**Contrastive ablation minus Gaussian LANE on matching seeds.** Positive values "
                             "favor using the auxiliary classifier and weighting without the contrastive term.",
                             table(["Dataset", "Noise", "Target", "Metric", "Pairs", "Difference (pp)", "Wins"],
                                   no_contrastive)])
        published = list(published_rows(frame))
        if published:
            sections.extend(["**Context against published BERT LANE scores.** These gaps are descriptive. "
                             "The local split, training budget, backbone or augmentation may differ.",
                             table(["Dataset", "Shuffle target", "Local method", "Metric", "Local",
                                    "Paper LANE", "Gap (pp)"], published)])
        rows = diagnostics(records)
        if rows:
            sections.extend(["**LANE diagnostics at 20% requested shuffle.** The confusion counts pool the "
                             "best-validation checkpoints. Weight summaries use the final training epoch.",
                             table(["Dataset", "Seeds", "ALM ROC-AUC (%)", "Precision at lowest 5% (%)",
                                    "Changed weight <0.1", "Unchanged weight <0.1", "Largest test confusions"], rows)])
        rare_rows = rare_emotion_rows(records) if suite == "bow" else []
        if rare_rows:
            sections.extend(["**Eight least frequent GoEmotions test labels.** Counts pool "
                             "paired seed predictions at 20% requested shuffle.",
                             table(["Label", "Pooled support", "Gaussian recall", "Sigmoid recall",
                                    "Gaussian F1", "Sigmoid F1"], rare_rows)])
    write_measurement_block(EVIDENCE_PATH, "Saved run evidence", [part for part in sections if part])
    write_measurement_block(REPORT_PATH, "Saved run summary", compact)
    print(REPORT_PATH)


if __name__ == "__main__":
    write_report()
