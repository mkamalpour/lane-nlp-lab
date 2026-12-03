"""Plots, summary tables, markdown report and zip export."""
import json
from pathlib import Path
import shutil
import tempfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .paper import AUTHORS_CODE, PAPER_URL, paper_comparison


def summarize(df, key, metric="macro_f1"):
    g = df.groupby([key, "rate"])[metric].agg(["mean", "std"]).reset_index()
    g["v"] = g.apply(lambda r: f"{r['mean']:.3f}" if pd.isna(r["std"])
                     else f"{r['mean']:.3f} ± {r['std']:.3f}", axis=1)
    return g.pivot(index=key, columns="rate", values="v").reset_index()


def df_to_md(df):
    if df is None or len(df) == 0:
        return "_(none)_"
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = ["" if pd.isna(v) else f"{v:.4f}" if isinstance(v, float) else str(v) for v in r]
        out.append("| " + " | ".join(v.replace("|", r"\|").replace("\n", " ") for v in cells) + " |")
    return "\n".join(out)


def fig_label_dist(data):
    fig, ax = plt.subplots(figsize=(7, 3.2))
    c = data["train"].label.value_counts().reindex(range(data["n_classes"]), fill_value=0)
    if len(c) > 10:
        fig.set_size_inches(7, 7)
        ax.barh(data["names"], c.values, color="#168477")
        ax.invert_yaxis()
        ax.set_xlabel("Training rows")
    else:
        ax.bar(data["names"], c.values, color="#168477")
        ax.tick_params(axis="x", labelrotation=20)
        ax.set_ylabel("Training rows")
    ax.set_title("Training labels")
    fig.tight_layout()
    return fig


def fig_noise_matrix(P, names):
    fig, ax = plt.subplots(figsize=(5.5, 4.6))
    im = ax.imshow(P, cmap="viridis")
    fig.colorbar(im, ax=ax)
    if len(names) <= 12:
        ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=60, ha="right", fontsize=7)
        ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=7)
    ax.set_xlabel("Training label"); ax.set_ylabel("Original label")
    ax.set_title("Observed training-label transitions")
    fig.tight_layout()
    return fig


def fig_lines(df, key, title, metric="macro_f1"):
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, s in df.groupby(key):
        g = s.groupby("rate")[metric].agg(["mean", "std"]).fillna(0)
        ax.errorbar(g.index, g["mean"], yerr=g["std"], marker="o", capsize=3, label=str(name))
    ax.set_xlabel("noise rate"); ax.set_ylabel(f"test {metric}"); ax.set_title(title)
    ax.legend(fontsize=7); ax.grid(alpha=.3)
    fig.tight_layout()
    return fig


def fig_history(res):
    h = pd.DataFrame(res["history"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].plot(h.epoch, h.val_macro_f1, marker="o", label="val macro-F1")
    best = res["best"]
    axes[0].scatter(best["epoch"], best["test_macro_f1"], marker="D", label="test at selected epoch")
    axes[0].set_xlabel("epoch"); axes[0].legend(); axes[0].grid(alpha=.3)
    axes[1].plot(h.epoch, h.mean_lambda_clean, marker="o", label="mean weight: clean")
    axes[1].plot(h.epoch, h.mean_lambda_noisy, marker="o", label="mean weight: noisy")
    axes[1].set_xlabel("epoch"); axes[1].legend(); axes[1].grid(alpha=.3)
    fig.tight_layout()
    return fig


def fig_weights(res):
    w, alm, noisy = res["weights"], res["alm"], res["noisy"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    bins = np.linspace(0, 1, 21)
    lo, hi = np.percentile(alm, [1, 99])
    if lo == hi:
        lo, hi = lo - .5, hi + .5
    b2 = np.linspace(lo, hi, 40)
    for mask, label in ((~noisy, "Unchanged"), (noisy, "Changed")):
        if mask.any():
            axes[0].hist(w[mask], bins=bins, alpha=.6, label=label)
            axes[1].hist(np.clip(alm[mask], lo, hi), bins=b2, alpha=.6, label=label)
    axes[0].set_title("Final applied training weights")
    axes[1].set_title("Average margin (1st–99th percentile range)")
    for ax in axes:
        ax.set_ylabel("Training rows")
        ax.legend()
    fig.tight_layout()
    return fig


def keep_fig(store, name, fig):
    old = store["figs"].get(name)
    store["figs"][name] = fig
    if old is not None and old is not fig:
        plt.close(old)
    plt.close(fig)
    return fig


def build_report_md(store):
    d, nz = store.get("data"), store.get("noise")
    L = ["# LANE Lab Experiment Report", "",
         f"[Conference paper]({PAPER_URL}) · [Authors' repository]({AUTHORS_CODE})", ""]
    if d:
        meta = d["metadata"]
        L += ["## Data and protocol", f"- Dataset · {d['name']}", f"- Classes · {d['n_classes']}",
              f"- Rows · train {len(d['train'])}, validation {len(d['val'])}, test {len(d['test'])}",
              f"- Split and subset seed · {meta['split_seed']}",
              "- Only training labels receive synthetic noise. Validation and test retain their supplied labels.",
              "- Macro-F1 averages over the loaded class vocabulary. Accuracy and weighted F1 are also exported.",
              "- The validation split selects hyperparameters and epochs. Held-out test scores are reported for the selected model.", ""]
    if nz:
        L += ["## Current noise preview", f"- {nz['kind']} · requested {nz['rate']:.0%} · "
              f"changed {nz['real']:.2%} · seed {nz['seed']}", ""]
    L += ["## Classic classifiers", "Test macro-F1 across seeds.", ""]
    c = store.get("classic")
    L += [df_to_md(summarize(c, "model")) if c is not None else "_(not run)_", ""]
    L += ["## Individual LANE and baseline runs", ""]
    runs = store.get("lane_runs") or []
    L += [df_to_md(pd.DataFrame(runs)) if runs else "_(not run)_", ""]
    L += ["## Ablations and project comparisons", "Test macro-F1 across seeds.", ""]
    a = store.get("ablation")
    L += [df_to_md(summarize(a, "config")) if a is not None else "_(not run)_", ""]
    reference = paper_comparison(d, a)
    if not reference.empty:
        L += ["## Published benchmark comparison", "",
              "Local scores come from the comparison sweep. The paper averages five runs. "
              "The descriptive difference is local minus published mean in percentage points. "
              "Interpret it in the context of the local backbone, split limits, and augmentation.", "", df_to_md(reference), ""]
    L += ["## Method and limitations", "",
          "The local implementation follows the published margin, ALM weighting and label-aware "
          "contrastive loss. It uses mean-reduced losses, a normalized projection with configurable temperature, "
          "a configurable similarity floor and deletion/swap augmentation. The default encoder is bag-of-words. "
          "The optional BERT backbone retains these local choices. The AUM benchmark uses a simplified threshold, "
          "and GoEmotions uses single-label records from the supplied archive.", "",
          "## Analysis to complete", "",
          "Explain which classifiers degraded most, how LANE compared with matched CE, "
          "and how your project variation changed the results. Discuss seed count, subsets, "
          "augmentation, preprocessing and any differences with the paper.", ""]
    return "\n".join(L)


def export_zip(store):
    data = store.get("data")
    if data is None:
        raise ValueError("Load a dataset before exporting.")
    output = Path(tempfile.mkdtemp(prefix="lane-export-"))
    with tempfile.TemporaryDirectory(prefix="lane-report-") as tmp:
        root = Path(tmp)
        (root / "figures").mkdir()
        (root / "report.md").write_text(build_report_md(store), encoding="utf-8")
        manifest = {"dataset": data["name"], "class_names": data["names"], **data["metadata"]}
        (root / "dataset.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        pd.concat([data[split][["row_id", "label"]].assign(split=split)
                   for split in ("train", "val", "test")]).to_csv(root / "split_rows.csv", index=False)
        preview = store.get("noise")
        if preview is not None:
            (root / "noise_preview.json").write_text(
                json.dumps({key: value for key, value in preview.items() if key != "y_noisy"}, indent=2),
                encoding="utf-8",
            )
            train = data["train"]
            train[["row_id", "label"]].assign(training_label=preview["y_noisy"]).to_csv(
                root / "noise_preview_labels.csv", index=False,
            )
        classic = store.get("classic")
        if classic is not None:
            classic.to_csv(root / "classic_results.csv", index=False)
            if "confusions" in classic.attrs:
                classic.attrs["confusions"].to_csv(root / "classic_confusions.csv", index=False)
        if store.get("lane_runs"):
            pd.DataFrame(store["lane_runs"]).to_csv(root / "lane_runs.csv", index=False)
        for index, detail in enumerate(store.get("lane_details", []), start=1):
            detail["history"].to_csv(root / f"lane_{index}_history.csv", index=False)
            detail["confusion"].to_csv(root / f"lane_{index}_confusion.csv", index=False)
        ablation = store.get("ablation")
        if ablation is not None:
            ablation.to_csv(root / "ablation_results.csv", index=False)
        reference = paper_comparison(data, ablation)
        if not reference.empty:
            reference.to_csv(root / "paper_comparison.csv", index=False)
        for name, figure in store["figs"].items():
            figure.savefig(root / "figures" / f"{name}.png", dpi=150)
        return shutil.make_archive(str(output / "lane_lab_results"), "zip", root)
