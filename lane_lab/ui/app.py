"""Gradio workbench for cached text datasets and label-noise experiments."""

import gradio as gr
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import torch
from sklearn.metrics import confusion_matrix

from lane_lab.data.audit import audit_splits
from lane_lab.data.datasets import get_dataset_info, load_dataset_splits
from lane_lab.data.local import load_local_splits
from lane_lab.data.noise import make_noisy_labels
from lane_lab.models.classic import CLASSIC_MODEL_CONFIGS, ClassicTextClassifier
from lane_lab.models.corpus import cluster_corpus, index_corpus, search_corpus
from lane_lab.models.lane import LANEConfig, run_lane_experiment
from lane_lab.training.trainer import get_device
from lane_lab.utils.paths import DATASETS_DIR

DATASETS = ("sst5", "goemotions", "agnews", "dbpedia", "imdb", "yahoo", "yelp")
LOCAL_DATASET = "local"
NOISE = [("Paper shuffle", "paper_shuffle"), ("Symmetric flips", "symmetric")]
VARIANTS = {"ce": "Cross-entropy reference", "lane": "Local LANE",
            "lane_sim": "LANE without semantic margins", "lane_alm": "LANE without ALM weighting"}

CSS = """
.gradio-container { max-width: 1280px !important; margin: auto !important; }
#masthead {
    background: #101d2c; padding: 28px clamp(20px, 5vw, 56px);
    border-radius: 12px; border-left: 5px solid #e8ba6e; margin-bottom: 12px;
}
#masthead h1 {
    color: #f7f1e7; font: 600 clamp(2.4rem, 6vw, 4rem)/1 Georgia, serif;
    letter-spacing: -.055em; margin: 0 0 12px;
}
#masthead p { margin: 0; color: #c9d4e0; font-size: 15px; }
.workbench-controls { padding: 14px; border: 1px solid var(--border-color-primary); }
"""


def _dataset_name(dataset):
    return "Uploaded dataset" if dataset == LOCAL_DATASET else get_dataset_info(dataset).name


def _load_dataset(dataset, upload=None, text_column="text", label_column="label", split_seed=42):
    name = _dataset_name(dataset)
    skipped = 0
    try:
        if dataset == LOCAL_DATASET:
            splits, skipped = load_local_splits(upload, text_column, label_column, split_seed)
        else:
            splits = load_dataset_splits(dataset, cache_dir=str(DATASETS_DIR))
        if "train" not in splits:
            raise ValueError(f"{name} has no cached training split.")
        reports = audit_splits(splits)
    except (OSError, KeyError, ValueError) as exc:
        raise gr.Error(str(exc)) from exc

    options = list(reports)
    counts = " · ".join(f"{key}: {len(frame):,}" for key, frame in splits.items())
    preview = splits["train"][["text", "label"]].head(12)
    return (
        {"dataset": dataset, "splits": splits, "reports": reports},
        f"**{name}** · {counts}" + (f" · {skipped:,} blank rows skipped" if skipped else ""),
        gr.update(choices=options, value=options[0]), reports[options[0]], preview,
    )


def _show_report(state, report):
    return state["reports"].get(report) if state and report else None


def _training_data(state, dataset, method, rate, seed):
    if state is None or state["dataset"] != dataset:
        raise gr.Error("Load the selected dataset in Dataset audit first.")
    if seed is None:
        raise gr.Error("Enter a seed.")
    splits = {}
    for key, raw in state["splits"].items():
        frame = raw[["text", "label"]].dropna().copy()
        frame["text"] = frame["text"].astype(str).str.strip()
        splits[key] = frame[frame["text"].ne("")].reset_index(drop=True)
    if "test" not in splits or splits["test"].empty:
        raise gr.Error("A non-empty test split is required.")

    train = splits["train"]
    validation = splits.get("validation", splits.get("val"))
    if validation is None:
        generator = np.random.default_rng(int(seed))
        validation_rows = []
        for indices in train.groupby("label", sort=False).indices.values():
            if len(indices) > 1:
                take = min(len(indices) - 1, max(1, round(0.15 * len(indices))))
                validation_rows.extend(generator.choice(indices, size=take, replace=False))
        validation = train.loc[sorted(validation_rows)]
        train = train.drop(validation_rows)
    if validation.empty:
        raise gr.Error("A non-empty validation split is required.")

    classes = sorted(train["label"].unique(), key=lambda label: (type(label).__name__, label))
    if len(classes) < 2:
        raise gr.Error("Training requires at least two classes.")
    label_map = {label: index for index, label in enumerate(classes)}
    class_names = None if dataset == LOCAL_DATASET else get_dataset_info(dataset).class_names
    names = []
    for label in classes:
        if class_names and isinstance(label, (int, np.integer)) and 0 <= label < len(class_names):
            names.append(class_names[label])
        else:
            names.append(str(label))

    data = []
    for frame in (train, validation, splits["test"]):
        labels = frame["label"].map(label_map)
        if labels.isna().any():
            raise gr.Error("A held-out split contains labels missing from the training split.")
        data.append((frame["text"].tolist(), labels.to_numpy(dtype=int)))
    train_text, train_labels = data[0]
    noisy, realized = make_noisy_labels(train_text, train_labels, len(names), method, rate / 100, int(seed))
    return data, names, noisy, realized


def _heatmap(actual, predicted, names, horizontal, vertical):
    matrix = confusion_matrix(actual, predicted, labels=range(len(names)))
    result = go.Figure(go.Heatmap(
        z=matrix.tolist(), x=names, y=names, colorscale="Cividis",
        hovertemplate=f"{horizontal}: %{{x}}<br>{vertical}: %{{y}}<br>Rows: %{{z}}<extra></extra>",
    ))
    result.update_layout(xaxis_title=horizontal, yaxis_title=vertical, height=440,
                         margin=dict(l=20, r=20, t=16, b=20))
    result.update_yaxes(autorange="reversed")
    return result


def _preview_noise(state, dataset, method, rate, seed):
    data, names, noisy, realized = _training_data(state, dataset, method, rate, seed)
    clean = data[0][1]
    return (
        f"**{_dataset_name(dataset)}** · Seed {int(seed)} · "
        f"{int(np.count_nonzero(clean != noisy)):,} / {len(clean):,} training labels "
        f"changed ({realized:.1%} observed, {rate:g}% requested).",
        _heatmap(clean, noisy, names, "Assigned label", "Original label"),
    )


def _metric_table(metrics):
    keys = [("accuracy", "Accuracy"), ("macro_f1", "Macro F1"), ("weighted_f1", "Weighted F1")]
    return pd.DataFrame([
        {"Metric": name, "Score (%)": round(100 * float(metrics[key]), 2)}
        for key, name in keys if key in metrics
    ])


def _run_summary(dataset, model, method, rate, realized, seed):
    method_name = {value: name for name, value in NOISE}[method]
    return (
        f"**{_dataset_name(dataset)} · {model}** · Seed {int(seed)} · "
        f"{method_name} ({realized:.1%} changed, {rate:g}% requested)"
    )


def _run_classic(state, dataset, method, rate, seed, model, tune):
    data, names, noisy, realized = _training_data(state, dataset, method, rate, seed)
    (train_x, _), (val_x, val_y), (test_x, test_y) = data
    try:
        classifier = ClassicTextClassifier(model)
        classifier.fit(train_x, noisy, val_x, val_y, tune=tune)
        metrics = classifier.evaluate(test_x, test_y)
        predictions = classifier.predict(test_x)
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    return (
        _run_summary(dataset, CLASSIC_MODEL_CONFIGS[model].name, method, rate, realized, seed),
        _metric_table(metrics),
        _heatmap(test_y, predictions, names, "Predicted label", "Test label"),
    )


def _run_lane(state, dataset, method, rate, seed, variant, backbone, epochs, batch_size, device):
    if device == "cuda" and not torch.cuda.is_available():
        raise gr.Error("CUDA is unavailable. Launch NLP Lab with the GPU environment.")
    resolved_device = str(get_device(device))
    is_bert = backbone == "bert-base-uncased"
    if is_bert and resolved_device != "cuda":
        raise gr.Error("Select CUDA for BERT in the workbench, or choose the bag-of-words backbone.")
    data, names, noisy, realized = _training_data(state, dataset, method, rate, seed)
    (train_x, train_y), (val_x, val_y), (test_x, test_y) = data
    config = LANEConfig(
        variant=variant, backbone=backbone, epochs=int(epochs), batch_size=int(batch_size),
        learning_rate=3e-5 if is_bert else 2e-3,
        num_classes=len(names), seed=int(seed), device=resolved_device, stat_scope="historical",
        max_length=48 if is_bert else 128, trainable_bert_layers=2 if is_bert else None,
        mixed_precision=not is_bert, num_workers=0,
    )
    try:
        result = run_lane_experiment(
            config, train_x, train_y, val_x, val_y, test_x, test_y, noisy, None, names
        )
    except torch.cuda.OutOfMemoryError as exc:
        raise gr.Error("The GPU ran out of memory. Lower the batch size and run again.") from exc
    except (ValueError, RuntimeError) as exc:
        raise gr.Error(str(exc)) from exc
    return (
        _run_summary(dataset, f"{VARIANTS[variant]} ({backbone}, {resolved_device.upper()})",
                     method, rate, realized, seed),
        _metric_table(result["test_metrics"]),
        pd.DataFrame(result["history"]),
    )


def _index_corpus(path, text_column):
    try:
        corpus = index_corpus(path, text_column)
    except (OSError, ValueError) as exc:
        raise gr.Error(str(exc)) from exc
    status = f"Indexed {len(corpus['texts']):,} documents."
    return corpus, status, None, None


def _explore_corpus(action, corpus, *args):
    if corpus is None:
        raise gr.Error("Build the corpus index first.")
    try:
        return action(corpus, *args)
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc


def build_ui():
    """Build the workbench and bind controls to their backend."""
    has_cuda = torch.cuda.is_available()
    device_choices = [("CPU", "cpu")]
    backbones = [("Bag of words", "bow")]
    if has_cuda:
        device_choices.insert(0, (torch.cuda.get_device_name(0), "cuda"))
        backbones.append(("BERT-base (top two layers)", "bert-base-uncased"))
    theme = gr.themes.Soft(primary_hue="amber", secondary_hue="slate", neutral_hue="slate",
                           font=["system-ui", "sans-serif"])
    with gr.Blocks(title="NLP Lab", theme=theme, css=CSS) as demo:
        state = gr.State(None)
        gr.HTML(
            '<header id="masthead"><h1>NLP Lab</h1>'
            '<p>Text dataset audits, search, clustering, and classification experiments</p></header>'
        )
        with gr.Row(elem_classes=["workbench-controls"]):
            dataset = gr.Dropdown(
                choices=[(get_dataset_info(key).name, key) for key in DATASETS]
                + [("Upload your own", LOCAL_DATASET)],
                value="sst5", label="Dataset",
            )
            method = gr.Dropdown(NOISE, value="paper_shuffle", label="Training noise")
            rate = gr.Slider(0, 100, value=0, step=1, label="Requested noise (%)")
            seed = gr.Number(value=42, minimum=0, maximum=2**32 - 1, precision=0, label="Seed")
        dataset_status = gr.Markdown("Load a dataset to start.")

        with gr.Tabs():
            with gr.Tab("Dataset audit"):
                with gr.Column(visible=False) as upload_fields:
                    upload = gr.File(
                        label="Text dataset", file_types=[".csv", ".jsonl", ".parquet"], type="filepath",
                    )
                    with gr.Row():
                        text_column = gr.Textbox(value="text", label="Text column")
                        label_column = gr.Textbox(value="label", label="Label column")
                        split_seed = gr.Number(value=42, minimum=0, maximum=2**32 - 1,
                                               precision=0, label="Split seed")
                load = gr.Button("Load and audit dataset", variant="primary")
                report = gr.Dropdown(label="Audit report")
                report_table = gr.Dataframe(label="Audit results", interactive=False)
                with gr.Accordion("Training sample", open=False):
                    preview = gr.Dataframe(interactive=False, wrap=True)

            with gr.Tab("Noise preview"):
                gr.Markdown("Inspect original and assigned training labels for the current noise settings.")
                preview_noise = gr.Button("Preview training noise", variant="primary")
                noise_status = gr.Markdown()
                noise_plot = gr.Plot(label="Training label transitions")

            with gr.Tab("Classical baselines"):
                with gr.Row():
                    classic_model = gr.Dropdown(
                        [(config.name, key) for key, config in CLASSIC_MODEL_CONFIGS.items()],
                        value="logistic_regression", label="TF-IDF classifier",
                    )
                    tuning = gr.Checkbox(value=False, label="Tune on validation macro F1")
                classic = gr.Button("Run classical baseline", variant="primary")
                classic_status = gr.Markdown()
                classic_metrics = gr.Dataframe(label="Test metrics", interactive=False)
                classic_plot = gr.Plot(label="Test confusion matrix")

            with gr.Tab("LANE experiments"):
                gr.Markdown(
                    "Use the same backbone, data, and seed to compare objectives. These are local "
                    "runs. A paper comparison also requires matching data, augmentation, and evaluation settings."
                )
                with gr.Row():
                    variant = gr.Dropdown([(name, key) for key, name in VARIANTS.items()],
                                          value="lane", label="Training objective")
                    backbone = gr.Dropdown(
                        backbones,
                        value="bow", label="Backbone",
                    )
                    epochs = gr.Slider(1, 25, value=3, step=1, label="Epochs")
                    batch = gr.Slider(2, 128, value=32, step=2, label="Batch size")
                    device = gr.Dropdown(device_choices, value=device_choices[0][1], label="Device")
                if not has_cuda:
                    gr.Markdown("Launch with the GPU environment to use BERT.")
                lane = gr.Button("Run local LANE experiment", variant="primary")
                lane_status = gr.Markdown()
                lane_metrics = gr.Dataframe(label="Test metrics", interactive=False)
                lane_history = gr.Dataframe(label="Epoch history", interactive=False)

            with gr.Tab("Explore text"):
                corpus_state = gr.State()
                corpus_file = gr.File(
                    label="Corpus", file_types=[".csv", ".jsonl", ".parquet"], type="filepath",
                )
                corpus_column = gr.Textbox(value="text", label="Text column")
                index = gr.Button("Build text index", variant="primary")
                index_status = gr.Markdown()
                with gr.Row():
                    query = gr.Textbox(label="Search query")
                    search = gr.Button("Search")
                hits = gr.Dataframe(label="Search results", interactive=False, wrap=True)
                with gr.Row():
                    count = gr.Slider(2, 20, value=5, step=1, label="Clusters")
                    cluster = gr.Button("Find document clusters")
                clusters = gr.Dataframe(label="Cluster summaries", interactive=False, wrap=True)
                corpus_outputs = [corpus_state, index_status, hits, clusters]
                for field in (corpus_file, corpus_column):
                    field.change(lambda: (None, None, None, None), outputs=corpus_outputs)
                index.click(_index_corpus, [corpus_file, corpus_column], corpus_outputs)
                search.click(
                    lambda corpus, text: _explore_corpus(search_corpus, corpus, text),
                    [corpus_state, query], hits,
                )
                cluster.click(
                    lambda corpus, groups, random_seed: _explore_corpus(
                        cluster_corpus, corpus, int(groups), int(random_seed or 0),
                    ),
                    [corpus_state, count, seed], clusters,
                )

        controls = [state, dataset, method, rate, seed]
        results = [noise_status, noise_plot, classic_status, classic_metrics, classic_plot,
                   lane_status, lane_metrics, lane_history]
        audit_outputs = [state, dataset_status, report, report_table, preview]

        def reset_dataset():
            return (None, "Load the selected dataset in Dataset audit.",
                    gr.update(choices=[], value=None), None, None, *([None] * len(results)))

        dataset.input(
            lambda selected: (gr.update(visible=selected == LOCAL_DATASET), *reset_dataset()),
            dataset, [upload_fields, *audit_outputs, *results],
        )
        for field in (upload, text_column, label_column, split_seed):
            field.change(reset_dataset, outputs=[*audit_outputs, *results])
        load.click(_load_dataset, [dataset, upload, text_column, label_column, split_seed], audit_outputs)
        report.change(_show_report, [state, report], report_table)
        backbone.input(
            lambda selected: (1, gr.update(maximum=16, value=16),
                              gr.update(choices=device_choices[:1], value="cuda"))
            if selected == "bert-base-uncased"
            else (3, gr.update(maximum=128, value=32),
                  gr.update(choices=device_choices, value=device_choices[0][1])),
            backbone, [epochs, batch, device],
        )
        preview_noise.click(_preview_noise, controls, [noise_status, noise_plot])
        classic.click(
            _run_classic, controls + [classic_model, tuning],
            [classic_status, classic_metrics, classic_plot],
        )
        lane.click(
            _run_lane, controls + [variant, backbone, epochs, batch, device],
            [lane_status, lane_metrics, lane_history],
        )
    return demo, state, {}
