"""Gradio workspace for the LANE course experiments."""
import argparse
import logging
from pathlib import Path
from tempfile import mkdtemp

import gradio as gr
import numpy as np
import pandas as pd

from content import CONCEPTS, GUIDE
from core import classic as C, data as D, lane as L, noise as Nz, report as R
from core.assignment_report import REPORT_PATH, progress_rows
from core.experiments import PRESETS, parse_rates, parse_seeds, run_comparison
from core.paper import PAPER_URL, paper_comparison

LOGGER = logging.getLogger(__name__)
BACKBONES = [
    ("Bag of words · quick CPU runs", "bow"),
    ("DistilBERT · distilbert-base-uncased", "distilbert-base-uncased"),
    ("BERT · bert-base-uncased", "bert-base-uncased"),
    ("RoBERTa · roberta-base", "roberta-base"),
]
NOISE_CHOICES = [
    ("Shuffle selected labels · paper protocol", "paper_shuffle"),
    ("Uniform random flip", "symmetric"),
    ("Fixed class mapping", "asymmetric"),
    ("Nearby ordinal class", "ordinal"),
    ("Nearby emotion on the Plutchik wheel · GoEmotions", "emotion_wheel"),
    ("Similar text centroid", "centroid"),
]
DEFAULT_NOISE = "paper_shuffle"
QUEUE = {"concurrency_id": "experiment-workspace", "concurrency_limit": 1}
EXPORT_EMPTY = "Build an export to download the report and results for this workspace."
ORIGINAL_LABELS = "Original training labels are active."
CSS = """
.gradio-container.lane-workspace, .lane-workspace {
    max-width: 1320px !important;
    margin: 0 auto !important;
    padding: clamp(14px, 3vw, 40px) !important;
}
#lane-masthead {
    display: grid;
    grid-template-columns: minmax(0, 1fr) auto;
    align-items: end;
    gap: 20px;
    background: linear-gradient(115deg, #10263c 0%, #143b4b 100%);
    border: 1px solid #234e5c;
    border-radius: 14px;
    padding: clamp(22px, 4vw, 48px);
    color: #f6fbfc;
    margin-bottom: 14px;
}
#lane-masthead .course {
    color: #9edbd5;
    font-size: 0.75rem;
    font-weight: 750;
    letter-spacing: 0.12em;
    text-transform: uppercase;
}
#lane-masthead h1 {
    font-size: clamp(2.35rem, 5vw, 4rem);
    line-height: 1.02;
    letter-spacing: -0.065em;
    margin: 7px 0 10px;
    color: inherit;
}
#lane-masthead p { color: #e0eff2; margin: 0; line-height: 1.5; }
#lane-masthead .dataset-caption {
    border-left: 2px solid #81ccc2;
    padding-left: 14px;
    font-size: .9rem;
    font-weight: 650;
}
#lane-tabs [role="tablist"], #lane-tabs .tab-nav {
    flex-wrap: wrap;
    gap: 2px 6px;
    margin-bottom: 8px;
}
#lane-tabs [role="tab"] { white-space: normal; text-align: left; }
#lane-tabs [role="tab"][aria-selected="true"] { font-weight: 750; }
#lane-tabs [role="tabpanel"] { min-width: 0; padding-top: 10px; }
.lane-section h2 { margin-bottom: .25rem; letter-spacing: -.034em; }
.lane-section p { max-width: 74ch; }
.lane-status {
    border-inline-start: 3px solid #34857d !important;
    padding: .55rem .8rem !important;
}
.lane-actions { align-items: center; }
.lane-actions button { min-height: 42px; }
.lane-workspace :is(button, input, textarea, select):focus-visible {
    outline: 2px solid #29867d;
    outline-offset: 3px;
}
@media (max-width: 700px) {
    #lane-masthead { grid-template-columns: 1fr; align-items: start; gap: 14px; }
    #lane-tabs [role="tab"] { min-height: 42px; }
}
"""


def workspace():
    return {
        "data": None, "noise": None, "sim": None, "classic": None,
        "lane_runs": [], "lane_details": [], "ablation": None, "figs": {},
    }


def integer(value, label, minimum=0):
    if value is None or not np.isfinite(value) or int(value) != value or value < minimum:
        raise ValueError(f"{label} must be a whole number of at least {minimum}.")
    return int(value)


def current_data(state):
    if state["data"] is None:
        raise ValueError("Open Dataset and load a dataset first.")
    return state["data"]


def similarity(state, needed):
    if not needed:
        return None
    if state["sim"] is None:
        data = current_data(state)
        train = data["train"]
        state["sim"] = Nz.class_similarity(train.text.tolist(), train.label.to_numpy(), data["n_classes"])
    return state["sim"]


def noise_settings(state):
    noise = state["noise"]
    return (noise["kind"], noise["gamma"], noise["tau"]) if noise else (DEFAULT_NOISE, 1.0, 0.05)


def csv_download(df, name):
    path = Path(mkdtemp(prefix="lane-lab-")) / name
    df.to_csv(path, index=False)
    return str(path)


def error_message(exc):
    if not isinstance(exc, (ValueError, OSError)):
        LOGGER.exception("Workspace operation failed")
    return f"Could not finish. {exc}"


def load_data_fn(source, upload, path, max_train, max_eval, seed, text_col, label_col):
    data = D.load_data(
        source, upload or (path or "").strip() or None,
        integer(max_train, "Training limit") or None,
        integer(max_eval, "Evaluation limit") or None,
        integer(seed, "Dataset seed"), text_col, label_col,
    )
    new_state = workspace()
    new_state["data"] = data
    summary = pd.DataFrame([
        {"Split": label, "Rows": len(data[key]), "Classes present": data[key].label.nunique()}
        for key, label in [("train", "Training"), ("val", "Validation"), ("test", "Test")]
    ])
    preview = data["train"].sample(min(6, len(data["train"])), random_state=0).copy()
    preview["Label"] = preview.label.map(dict(enumerate(data["names"])))
    preview = preview[["Label", "text"]].rename(columns={"text": "Training text"})
    figure = R.keep_fig(new_state, "label_dist", R.fig_label_dist(data))
    sizes = data["metadata"]["original_sizes"]
    is_subset = any(len(data[split]) < size for split, size in sizes.items())
    scope = "Subset of the supplied splits" if is_subset else "Complete eligible splits"
    if source == D.SOURCES[0]:
        scope = "Synthetic practice data"
    elif source == D.SOURCES[2]:
        scope += " (single-label examples)"
    message = f"**{source} loaded.** {scope}. {data['n_classes']} classes in the label vocabulary."
    return new_state, message, summary, figure, preview


def apply_noise_fn(state, kind, rate_pct, gamma, tau, seed):
    data = current_data(state)
    train, classes = data["train"], data["n_classes"]
    labels = train.label.to_numpy()
    rate = float(rate_pct) / 100
    seed = integer(seed, "Noise seed")
    sim = similarity(state, rate > 0 and Nz.needs_similarity(kind, data["mode"]))
    noisy, real = Nz.make_noisy(
        train.text.tolist(), labels, classes, kind, rate, seed, gamma, tau, sim, mode=data["mode"],
    )
    counts = np.zeros((classes, classes), dtype=int)
    np.add.at(counts, (labels, noisy), 1)
    totals = counts.sum(axis=1)
    probs = np.divide(counts, totals[:, None], out=np.zeros_like(counts, dtype=float), where=totals[:, None] > 0)
    stats = pd.DataFrame({
        "Class": data["names"], "Training rows": totals,
        "Labels changed": totals - counts.diagonal(),
    })
    figure = R.fig_noise_matrix(probs, data["names"])
    R.keep_fig(state, "noise_matrix", figure)
    state["noise"] = dict(kind=kind, rate=rate, real=real, seed=seed, gamma=gamma, tau=tau, y_noisy=noisy)
    label = dict((key, name) for name, key in NOISE_CHOICES).get(kind, kind)
    return (
        state,
        f"**{label} applied.** Target {rate:.1%} · changed {real:.1%} "
        f"({np.count_nonzero(labels != noisy):,} labels) · seed {seed}.",
        figure,
        stats,
    )


def classic_fn(state, models, rates, seeds, tune):
    unchanged = [gr.skip()] * 9
    log = ""
    try:
        data = current_data(state)
        rates, seeds = parse_rates(rates), parse_seeds(seeds)
        if not models:
            raise ValueError("Select at least one classifier.")
        kind, gamma, tau = noise_settings(state)
        log = f"{len(models) * len(rates) * len(seeds)} evaluations · noise: {kind}\n"
        yield log, *unchanged
        sim = similarity(state, any(rates) and Nz.needs_similarity(kind, data["mode"]))
        for message, results in C.run_classic(data, models, rates, seeds, kind, gamma, tau, tune, sim):
            log += message + "\n"
            yield log, *unchanged
        summary = sweep_summary(results, "model")
        figure = R.fig_lines(results, "model", "Classic baselines")
        metrics_file = csv_download(results, "classic_results.csv")
        confusions = results.attrs.get("confusions")
        confusion_file = csv_download(confusions, "classic_confusions.csv") if confusions is not None else None
        state["classic"] = results
        R.keep_fig(state, "classic_noise", figure)
        yield (log + "Results ready.", summary, figure, results, metrics_file, confusion_file, state,
               EXPORT_EMPTY, None, "Classic baselines updated. Build a new export when ready.")
    except Exception as exc:
        yield log + error_message(exc), *unchanged


def lane_fn(state, variant, backbone, epochs, batch_size, lr, weight_fn, sim_source,
            stat_scope, aug, temp, scl_weight, w_min, warmup, drop_after, max_len, seed, device):
    unchanged = [gr.skip()] * 9
    log = ""
    try:
        data = current_data(state)
        noise = state["noise"]
        noisy = noise["y_noisy"] if noise else data["train"].label.to_numpy()
        cfg = L.LaneConfig(
            variant=variant, backbone=backbone, epochs=integer(epochs, "Epochs", 1),
            batch_size=integer(batch_size, "Batch size", 2), lr=float(lr), weight_fn=weight_fn,
            sim_source=sim_source, stat_scope=stat_scope, aug_factor=integer(aug, "Augmented copies"),
            temperature=float(temp), scl_weight=float(scl_weight), w_min=float(w_min),
            warmup_epochs=integer(warmup, "Weighting warm-up"),
            aum_drop_after=integer(drop_after, "AUM drop epoch", 1),
            max_len=integer(max_len, "Maximum token length", 1), seed=integer(seed, "Model seed"),
            device=device,
        )
        log = (
            f"Training labels: {noise['kind']} · {noise['real']:.1%} changed · noise seed {noise['seed']}.\n"
            if noise else "Training labels: original dataset labels.\n"
        )
        yield log, *unchanged
        for event, value in L.train_lane(cfg, data, noisy):
            if event == "log":
                log += value + "\n"
                yield log, *unchanged
            else:
                result = value
        best = result["best"]
        row = {
            "run": len(state["lane_runs"]) + 1,
            **result["config"],
            "noise": noise["kind"] if noise else "none",
            "rate": noise["rate"] if noise else 0.0,
            "realized_rate": noise["real"] if noise else 0.0,
            "noise_seed": noise["seed"] if noise else None,
            "gamma": noise["gamma"] if noise else None,
            "tau": noise["tau"] if noise else None,
            "resolved_lr": result["resolved_lr"],
            "resolved_device": result["resolved_device"],
            "epoch": best["epoch"],
            "val_macro_f1": best["val_macro_f1"],
            "test_macro_f1": best["test_macro_f1"],
            "test_acc": best["test_acc"],
            "test_weighted_f1": best["test_weighted_f1"],
            "alm_auc": result["alm_auc"],
            "prec@5%": result["precision_at_5pct"],
            "seconds": result["seconds"],
        }
        history = pd.DataFrame(result["history"])
        confusion = pd.DataFrame(result["confusion_matrix"], columns=[f"Predicted: {name}" for name in data["names"]])
        confusion.insert(0, "Actual class", data["names"])
        figures = R.fig_history(result), R.fig_weights(result)
        R.keep_fig(state, f"lane_{row['run']}_history", figures[0])
        R.keep_fig(state, f"lane_{row['run']}_weights", figures[1])
        state["lane_runs"].append(row)
        state["lane_details"].append({"history": history, "confusion": confusion})
        fields = ["run", "variant", "backbone", "realized_rate", "epoch", "val_macro_f1", "test_macro_f1", "test_acc"]
        summary = pd.DataFrame(state["lane_runs"])[fields]
        yield (log + "Results ready.", summary, *figures, history, confusion, state, EXPORT_EMPTY, None,
               "LANE training updated. Build a new export when ready.")
    except Exception as exc:
        yield log + error_message(exc), *unchanged


def ablation_fn(state, presets, rates, seeds, backbone, epochs, batch_size, lr, aug, device):
    unchanged = [gr.skip()] * 9
    log = ""
    try:
        data = current_data(state)
        rates, seeds = parse_rates(rates), parse_seeds(seeds)
        if not presets:
            raise ValueError("Select at least one configuration.")
        kind, gamma, tau = noise_settings(state)
        log = f"{len(presets) * len(rates) * len(seeds)} runs queued · noise: {kind}\n"
        yield log, *unchanged
        sim = similarity(state, any(rates) and Nz.needs_similarity(kind, data["mode"]))
        for message, results in run_comparison(
            data, presets, rates, seeds, kind, gamma, tau, sim=sim,
            backbone=backbone, epochs=integer(epochs, "Epochs", 1),
            batch_size=integer(batch_size, "Batch size", 2), lr=float(lr),
            aug_factor=integer(aug, "Augmented copies"), device=device,
        ):
            log += message + "\n"
            yield log, *unchanged
        summary = sweep_summary(results, "config")
        figure = R.fig_lines(results, "config", "LANE comparisons")
        download = csv_download(results, "comparison_results.csv")
        state["ablation"] = results
        R.keep_fig(state, "ablation", figure)
        yield (log + "Results ready.", summary, figure, results, download, paper_comparison(data, results),
               state, EXPORT_EMPTY, None,
               "Comparison updated. Build a new export when ready.")
    except Exception as exc:
        yield log + error_message(exc), *unchanged


def report_fn(state):
    try:
        current_data(state)
        if state["classic"] is None and not state["lane_runs"] and state["ablation"] is None:
            raise ValueError("Complete a baseline, training run, or comparison before exporting.")
        return R.build_report_md(state), R.export_zip(state), "Export ready."
    except Exception as exc:
        return gr.skip(), gr.skip(), error_message(exc)


def section(title, instruction):
    gr.Markdown(f"## {title}\n{instruction}", elem_classes=["lane-section"])


def sweep_summary(results, key):
    summary = R.summarize(results, key)
    summary.columns = [column if column == key else f"{column:.0%}" for column in summary.columns]
    return summary


def table(label, **kwargs):
    return gr.Dataframe(label=label, interactive=False, **kwargs)


def status(message):
    return gr.Markdown(message, elem_classes=["lane-status"])


def progress(label):
    return gr.Textbox(label=label, lines=4, max_lines=10, interactive=False)


def backbone_field():
    return gr.Dropdown(BACKBONES, value="bow", label="Backbone", allow_custom_value=True)


def device_field():
    return gr.Dropdown([("Automatic", "auto"), ("CPU", "cpu"), ("CUDA GPU", "cuda")], value="auto", label="Device")


def sweep_method(kind=DEFAULT_NOISE):
    return f"Noise method for sweeps: **{kind}**."


def assignment_progress():
    return pd.DataFrame(progress_rows(),
                        columns=["Dataset", "Experiment", "Data coverage", "Saved runs", "Planned runs"])


def build_ui(allow_local_paths=True):
    theme = gr.themes.Soft(
        primary_hue="teal", secondary_hue="slate", neutral_hue="slate",
        font=["Segoe UI", "system-ui", "sans-serif"], font_mono=["Cascadia Mono", "ui-monospace", "monospace"],
    )
    with gr.Blocks(title="LANE Lab", theme=theme, css=CSS, elem_classes=["lane-workspace"]) as demo:
        state = gr.State(workspace())
        gr.HTML("""
<header id="lane-masthead">
    <div>
        <span class="course">NLP assignment workspace</span>
        <h1>LANE Lab</h1>
        <p>Run text-classification experiments with noisy labels.</p>
    </div>
    <p class="dataset-caption">SST-5 · GoEmotions</p>
</header>
""")
        with gr.Tabs(elem_id="lane-tabs") as tabs:
            with gr.Tab("Assignment", id="assignment"):
                section("Assignment workflow", "Load a dataset and work through the tabs to run baselines, compare LANE, and export your results.")
                if allow_local_paths:
                    with gr.Row():
                        quick_sst = gr.Button("Load SST-5", variant="primary")
                        quick_go = gr.Button("Load GoEmotions", variant="primary")
                    quick_status = status("Quick starts use the complete local dataset splits.")
                else:
                    gr.Markdown("Open **Dataset** and upload an assignment ZIP to begin.")
                with gr.Row():
                    gr.Markdown(
                        "### Run the assignment\n"
                        "1. **Dataset** — check the split sizes. The synthetic demo is for practice.\n"
                        "2. **Training noise** — choose the corruption method. Validation and test labels stay as supplied.\n"
                        "3. **Classic baselines** — run the TF-IDF course exercise.\n"
                        "4. **Comparisons** — evaluate CE, LANE and the sigmoid-weight extension on matched seeds.\n"
                        "5. **Export** — download the current workspace’s results."
                    )
                    accelerator = (
                        f"CUDA available · {L.torch.cuda.get_device_name(0)}"
                        if L.torch.cuda.is_available()
                        else "CPU training · CUDA is unavailable in this Python environment"
                    )
                    gr.Markdown(
                        f"### Training environment\n{accelerator}\n\n"
                        "Bag-of-words runs are useful for fast comparisons. Use BERT for the paper comparison "
                        "and disclose any dataset caps, backbone changes, or training differences."
                    )
                if allow_local_paths:
                    with gr.Row():
                        refresh_assignment = gr.Button("Refresh saved runs", scale=0)
                        report_path = REPORT_PATH
                        report_download = gr.DownloadButton("Download assignment report",
                                                           value=str(report_path) if report_path.is_file() else None,
                                                           scale=0)
                    assignment_table = table("Saved assignment runs", value=assignment_progress())
                    refresh_assignment.click(
                        lambda: (assignment_progress(), str(report_path) if report_path.is_file() else None),
                        outputs=[assignment_table, report_download], queue=False,
                    )
            with gr.Tab("Dataset", id="dataset"):
                section("Load a dataset", "Start with the synthetic demo, or select a dataset and upload its ZIP intact.")
                with gr.Row():
                    source = gr.Dropdown(D.SOURCES, value=D.SOURCES[0], label="Dataset")
                    upload = gr.File(label="Dataset file", type="filepath", file_types=[".zip", ".csv"], visible=False)
                path = gr.Textbox(
                    label="Or open a local dataset file", placeholder="SST-5.zip or go_emotions.zip",
                    info="With no upload or path, the app looks for the selected ZIP in its local dataset locations.",
                    visible=False,
                )
                with gr.Accordion("Dataset settings", open=False):
                    with gr.Row():
                        mtr = gr.Number(value=0, minimum=0, precision=0, label="Training row limit", info="0 uses all rows.")
                        mev = gr.Number(value=0, minimum=0, precision=0, label="Validation and test row limit", info="0 uses all rows.")
                        dseed = gr.Number(value=0, minimum=0, precision=0, label="Dataset seed")
                    with gr.Row(visible=False) as csv_fields:
                        tcol = gr.Textbox(value="text", label="CSV text column")
                        lcol = gr.Textbox(value="label", label="CSV label column")
                with gr.Row(elem_classes=["lane-actions"]):
                    b1 = gr.Button("Load dataset", variant="primary", scale=0)
                    st1 = status("No dataset loaded.")
                with gr.Row():
                    t1 = table("Dataset splits", min_width=240)
                    p1 = gr.Plot(label="Training label distribution", scale=2)
                e1 = table("Training examples", wrap=True)
                source.change(
                    lambda choice: (
                        gr.update(visible=choice != D.SOURCES[0], value=None),
                        gr.update(visible=allow_local_paths and choice != D.SOURCES[0], value=""),
                        gr.update(visible=choice == "Custom CSV"),
                    ),
                    source, [upload, path, csv_fields], queue=False,
                )

            with gr.Tab("Training noise"):
                section("Change training labels", "Validation and test labels stay as provided by the dataset. Apply 0% to use the original training labels.")
                with gr.Row():
                    nkind = gr.Dropdown(NOISE_CHOICES, value=DEFAULT_NOISE, label="Noise method")
                    nseed = gr.Number(value=0, minimum=0, precision=0, label="Noise seed")
                nrate = gr.Slider(0, 100, value=20, step=1, label="Target noise (%)")
                with gr.Accordion("Noise method details", open=False):
                    gr.Markdown("\n".join(f"- **{name}** · {Nz.KIND_HELP[key]}" for name, key in NOISE_CHOICES))
                    with gr.Row():
                        ngam = gr.Number(value=1.0, minimum=0, label="Distance penalty (gamma)",
                                         info="Used by ordinal and Plutchik-wheel noise.")
                        ntau = gr.Number(value=0.05, minimum=0, label="Centroid sampling temperature (tau)")
                with gr.Row(elem_classes=["lane-actions"]):
                    b2 = gr.Button("Apply noise", variant="primary", scale=0)
                    st2 = status(ORIGINAL_LABELS)
                with gr.Row():
                    p2 = gr.Plot(label="Observed transition matrix")
                    t2 = table("Changed labels by class")

            with gr.Tab("Classic baselines"):
                section("Run the classification exercise", "Train TF-IDF classifiers and compare on held-out test labels. Rates are fractions, so 0.2 means 20%.")
                classic_noise = status(sweep_method())
                cm = gr.CheckboxGroup(list(C.MODELS), value=C.DEFAULT_MODELS, label="Classifiers")
                with gr.Row():
                    cr = gr.Textbox(value="0, 0.1, 0.2, 0.4", label="Noise rates")
                    cs = gr.Textbox(value="0, 1, 2", label="Seeds")
                ct = gr.Checkbox(value=True, label="Tune hyperparameters on validation data")
                b3 = gr.Button("Run classic baselines", variant="primary")
                l3 = progress("Baseline progress")
                with gr.Row():
                    t3 = table("Test macro-F1 by noise rate (mean ± SD)")
                    p3 = gr.Plot(label="Macro-F1 across noise rates")
                with gr.Accordion("Run metrics and downloads", open=False):
                    metrics3 = table("Run metrics")
                    with gr.Row():
                        f3 = gr.File(label="Metrics CSV", interactive=False)
                        c3 = gr.File(label="Confusion matrices CSV", interactive=False)

            with gr.Tab("LANE training"):
                section("Train a neural classifier", "Run cross-entropy or the local LANE adaptation. The best epoch is chosen using validation macro-F1.")
                lane_noise = status(ORIGINAL_LABELS)
                variant_labels = [
                    ("LANE · local adaptation", "lane"), ("Cross-entropy baseline", "ce"),
                    ("AUM drop · simplified", "aum_drop"), ("LANE with AUM weights", "lane_sim"),
                    ("LANE without sample weighting", "lane_alm"),
                ]
                with gr.Row():
                    lv = gr.Dropdown(variant_labels, value="lane", label="Training variant")
                    lb = backbone_field()
                    ldev = device_field()
                with gr.Row():
                    le = gr.Number(value=8, minimum=1, precision=0, label="Epochs")
                    lbs = gr.Number(value=32, minimum=2, precision=0, label="Batch size")
                    lseed = gr.Number(value=0, minimum=0, precision=0, label="Model seed")
                with gr.Accordion("Advanced training settings", open=False):
                    gr.Markdown("\n".join(f"- **{name}** · {L.VARIANT_HELP[key]}" for name, key in variant_labels))
                    with gr.Row():
                        llr = gr.Number(value=0.0, minimum=0, label="Learning rate", info="0 selects a backbone-specific default.")
                        lml = gr.Number(value=64, minimum=1, precision=0, label="Maximum transformer tokens")
                    with gr.Row():
                        lwf = gr.Dropdown(["gauss", "sigmoid", "linear"], value="gauss", label="Sample weight curve")
                        lss = gr.Dropdown(["learned", "centroid", "uniform"], value="learned", label="Class similarity source")
                        lsc = gr.Dropdown(
                            [("Current batch", "batch"), ("Previous epoch", "epoch"),
                             ("Training history", "historical")],
                            value="batch", label="ALM statistics",
                        )
                    with gr.Row():
                        laug = gr.Number(value=1, minimum=0, precision=0, label="Augmented copies")
                        ltemp = gr.Number(value=0.1, minimum=0, label="Contrastive temperature")
                        lscl = gr.Number(value=1.0, minimum=0, label="Contrastive weight")
                    with gr.Row():
                        lwm = gr.Number(value=0.05, minimum=0, maximum=1, label="Similarity floor")
                        lwu = gr.Number(value=0, minimum=0, precision=0, label="Weighting warm-up epochs")
                        lda = gr.Number(value=2, minimum=1, precision=0, label="AUM-drop starts after epoch")
                b4 = gr.Button("Start training", variant="primary")
                l4 = progress("Training progress")
                t4 = table("Completed runs · best validation epoch")
                with gr.Row():
                    p4a = gr.Plot(label="Latest training history")
                    p4b = gr.Plot(label="Latest weight diagnostics")
                with gr.Accordion("Latest run details", open=False):
                    h4 = table("Epoch metrics")
                    c4 = table("Test confusion matrix · columns are predictions")

            with gr.Tab("Comparisons"):
                section("Compare baselines and project ideas", "Start with clean labels and 20% noise. Keep the backbone and seeds fixed when comparing variants.")
                compare_noise = status(sweep_method())
                ap = gr.CheckboxGroup(
                    list(PRESETS), value=["CE baseline", "LANE (local adaptation)", "LANE + sigmoid weights [idea]"],
                    label="Configurations",
                )
                with gr.Row():
                    ar = gr.Textbox(value="0, 0.2", label="Noise rates")
                    asd = gr.Textbox(value="0, 1, 2", label="Seeds")
                with gr.Accordion("Comparison training settings", open=False):
                    with gr.Row():
                        ab = backbone_field()
                        adev = device_field()
                        ae = gr.Number(value=6, minimum=1, precision=0, label="Epochs")
                    with gr.Row():
                        abs_ = gr.Number(value=32, minimum=2, precision=0, label="Batch size")
                        alr = gr.Number(value=0.0, minimum=0, label="Learning rate (0 = automatic)")
                        aaug = gr.Number(value=1, minimum=0, precision=0, label="Augmented copies")
                b5 = gr.Button("Run comparison", variant="primary")
                l5 = progress("Comparison progress")
                with gr.Row():
                    t5 = table("Test macro-F1 by noise rate (mean ± SD)")
                    p5 = gr.Plot(label="Macro-F1 across noise rates")
                with gr.Accordion("Run metrics and download", open=False):
                    metrics5 = table("Run metrics")
                    f5 = gr.File(label="Comparison results CSV", interactive=False)
                with gr.Accordion("Published benchmarks", open=True):
                    gr.Markdown(
                        "Load SST-5 or GoEmotions to see published reference scores. Local means and "
                        "differences are descriptive. Backbone, split limits, augmentation, and other "
                        f"settings affect the comparison. [Read the paper]({PAPER_URL})"
                    )
                    references = table("Published and local results")

            with gr.Tab("Export"):
                section("Export experiment results", "Download your metrics, figures, and a Markdown report draft. Add your own analysis before submitting.")
                with gr.Row(elem_classes=["lane-actions"]):
                    b6 = gr.Button("Build results ZIP", variant="primary", scale=0)
                    st6 = status("Complete an experiment to export its results.")
                f6 = gr.File(label="Results ZIP", interactive=False)
                m6 = gr.Markdown(EXPORT_EMPTY)

            with gr.Tab("Guide & concepts"):
                gr.Markdown(GUIDE)
                with gr.Accordion("Concepts and presentation questions", open=False):
                    gr.Markdown(CONCEPTS)

        export_reset = [m6, f6, st6]
        classic_outputs = [l3, t3, p3, metrics3, f3, c3]
        lane_outputs = [l4, t4, p4a, p4b, h4, c4]
        ablation_outputs = [l5, t5, p5, metrics5, f5, references]
        experiment_outputs = [*classic_outputs, *lane_outputs, *ablation_outputs]
        noise_state_outputs = [classic_noise, lane_noise, compare_noise]
        reset_outputs = [st2, p2, t2, *noise_state_outputs, *experiment_outputs, *export_reset]

        def load_and_reset(source, upload, path, *settings):
            try:
                if not allow_local_paths and source != D.SOURCES[0] and not upload:
                    raise ValueError("Upload the selected dataset to load it.")
                loaded = load_data_fn(source, upload, path if allow_local_paths else None, *settings)
            except Exception as exc:
                return gr.skip(), error_message(exc), *([gr.skip()] * (3 + len(reset_outputs)))
            return (
                *loaded, ORIGINAL_LABELS, None, None, sweep_method(), ORIGINAL_LABELS, sweep_method(),
                *([None] * (len(experiment_outputs) - 1)), paper_comparison(loaded[0]["data"]),
                EXPORT_EMPTY, None, "Complete an experiment to export its results.",
            )

        def apply_and_update(state, *settings):
            try:
                result = apply_noise_fn(state, *settings)
            except Exception as exc:
                return gr.skip(), error_message(exc), *([gr.skip()] * 8)
            method = sweep_method(state["noise"]["kind"])
            return *result, method, result[1], method, EXPORT_EMPTY, None, "Build an export for the current workspace."

        b1.click(
            load_and_reset, [source, upload, path, mtr, mev, dseed, tcol, lcol],
            [state, st1, t1, p1, e1, *reset_outputs], **QUEUE,
        )
        if allow_local_paths:
            def quick_load(name):
                result = load_and_reset(name, None, None, 0, 0, 0, "text", "label")
                if isinstance(result[0], dict):
                    return (
                        *result, gr.update(selected="dataset"), name, 0, 0, 0,
                        gr.update(visible=True, value=None), gr.update(visible=True, value=""),
                        gr.update(visible=False), result[1],
                    )
                return (*result, *([gr.skip()] * 8), result[1])

            quick_outputs = [
                state, st1, t1, p1, e1, *reset_outputs, tabs, source, mtr, mev, dseed,
                upload, path, csv_fields, quick_status,
            ]
            quick_sst.click(lambda: quick_load(D.SOURCES[1]), outputs=quick_outputs, **QUEUE)
            quick_go.click(lambda: quick_load(D.SOURCES[2]), outputs=quick_outputs, **QUEUE)
        b2.click(
            apply_and_update, [state, nkind, nrate, ngam, ntau, nseed],
            [state, st2, p2, t2, *noise_state_outputs, *export_reset], **QUEUE,
        )
        b3.click(classic_fn, [state, cm, cr, cs, ct], [*classic_outputs, state, *export_reset], **QUEUE)
        b4.click(
            lane_fn, [state, lv, lb, le, lbs, llr, lwf, lss, lsc, laug, ltemp, lscl, lwm, lwu, lda, lml, lseed, ldev],
            [*lane_outputs, state, *export_reset], **QUEUE,
        )
        b5.click(
            ablation_fn, [state, ap, ar, asd, ab, ae, abs_, alr, aaug, adev],
            [*ablation_outputs, state, *export_reset], **QUEUE,
        )
        b6.click(report_fn, state, export_reset, **QUEUE)
    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--share", action="store_true", help="Create a public Gradio link; require file uploads.")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    build_ui(allow_local_paths=not args.share).queue().launch(share=args.share, server_port=args.port)
