"""
Comprehensive Gradio UI for LANE Lab.
Multi-tab interface for dataset analysis, training, experiments, and results.
"""
import gradio as gr
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import asdict
import json
import logging

logger = logging.getLogger(__name__)


# Theme and CSS
CSS = """
.lane-container { max-width: 1600px !important; margin: 0 auto !important; }
.lane-header { 
    background: linear-gradient(135deg, #1e3a5f 0%, #2c5f7c 100%);
    border-radius: 12px; padding: 24px; margin-bottom: 16px;
    border: 1px solid #3a7a9a; color: #e8f4f8;
}
.lane-header h1 { margin: 0 0 8px 0; font-size: 2.2rem; font-weight: 700; }
.lane-header p { margin: 0; opacity: 0.9; }
.lane-tab { padding: 16px 0; }
.lane-section { 
    background: #f8fafc; border-radius: 8px; padding: 16px; margin-bottom: 16px;
    border: 1px solid #e2e8f0;
}
.lane-section h3 { margin-top: 0; color: #1e3a5f; }
.lane-metric { 
    background: white; border-radius: 8px; padding: 16px; 
    border: 1px solid #e2e8f0; text-align: center;
}
.lane-metric-value { font-size: 2rem; font-weight: 700; color: #1e3a5f; }
.lane-metric-label { font-size: 0.85rem; color: #64748b; text-transform: uppercase; }
.lane-status-ok { color: #059669; font-weight: 600; }
.lane-status-warn { color: #d97706; font-weight: 600; }
.lane-status-error { color: #dc2626; font-weight: 600; }
.gradio-container { font-family: 'Inter', 'Segoe UI', system-ui, sans-serif !important; }
"""


def create_header():
    """Create the main header."""
    return gr.HTML("""
    <div class="lane-header">
        <h1>🔬 LANE Lab</h1>
        <p>Learning with Noisy Labels Using Label-Aware Margins — Comprehensive NLP Toolkit</p>
        <div style="display: flex; gap: 16px; margin-top: 12px; flex-wrap: wrap;">
            <span style="background: rgba(255,255,255,0.1); padding: 4px 12px; border-radius: 20px; font-size: 0.85rem;">
                📊 10+ Datasets
            </span>
            <span style="background: rgba(255,255,255,0.1); padding: 4px 12px; border-radius: 20px; font-size: 0.85rem;">
                🤖 15+ Models
            </span>
            <span style="background: rgba(255,255,255,0.1); padding: 4px 12px; border-radius: 20px; font-size: 0.85rem;">
                ⚡ GPU Optimized
            </span>
            <span style="background: rgba(255,255,255,0.1); padding: 4px 12px; border-radius: 20px; font-size: 0.85rem;">
                📈 Full Tracking
            </span>
        </div>
    </div>
    """)


def create_dataset_tab():
    """Dataset management and analysis tab."""
    with gr.Tab("📊 Datasets", elem_classes=["lane-tab"]):
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### Dataset Manager")
                
                dataset_category = gr.Dropdown(
                    choices=["LANE Paper Datasets", "GLUE Benchmark", "Other NLP Datasets", "All"],
                    value="LANE Paper Datasets",
                    label="Category"
                )
                
                dataset_dropdown = gr.Dropdown(
                    choices=[],
                    label="Select Dataset",
                    allow_custom_value=True
                )
                
                refresh_btn = gr.Button("🔄 Refresh", variant="secondary")
                download_btn = gr.Button("⬇️ Download", variant="primary")
                load_btn = gr.Button("📂 Load for Analysis", variant="secondary")
                
                gr.Markdown("### Dataset Info")
                dataset_info = gr.Markdown("Select a dataset to see details.")
                
                gr.Markdown("### Cache Status")
                cache_status = gr.Markdown("Checking cache...")
                cache_stats = gr.Dataframe(
                    headers=["Metric", "Value"],
                    label="Cache Statistics",
                    interactive=False
                )
                
            with gr.Column(scale=2):
                gr.Markdown("### Dataset Preview")
                
                with gr.Tabs():
                    with gr.Tab("Samples"):
                        sample_table = gr.Dataframe(
                            label="Sample Data",
                            interactive=False,
                            wrap=True
                        )
                    
                    with gr.Tab("Statistics"):
                        stats_plot = gr.Plot(label="Label Distribution")
                        stats_table = gr.Dataframe(label="Split Statistics", interactive=False)
                    
                    with gr.Tab("Text Analysis"):
                        text_len_plot = gr.Plot(label="Text Length Distribution")
                        vocab_plot = gr.Plot(label="Vocabulary Stats")
                        text_stats = gr.Dataframe(label="Text Statistics", interactive=False)
                
                download_log = gr.Textbox(label="Download Log", lines=6, interactive=False)
                
    return {
        "dataset_category": dataset_category,
        "dataset_dropdown": dataset_dropdown,
        "refresh_btn": refresh_btn,
        "download_btn": download_btn,
        "load_btn": load_btn,
        "dataset_info": dataset_info,
        "cache_status": cache_status,
        "cache_stats": cache_stats,
        "sample_table": sample_table,
        "stats_plot": stats_plot,
        "stats_table": stats_table,
        "text_len_plot": text_len_plot,
        "vocab_plot": vocab_plot,
        "text_stats": text_stats,
        "download_log": download_log,
    }


def create_noise_tab():
    """Noise injection and analysis tab."""
    with gr.Tab("🔀 Noise Injection", elem_classes=["lane-tab"]):
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### Noise Configuration")
                
                noise_type = gr.Dropdown(
                    choices=[
                        ("Paper Shuffle (LANE)", "paper_shuffle"),
                        ("Symmetric Flip", "symmetric"),
                        ("Asymmetric Flip", "asymmetric"),
                        ("Ordinal (SST-5)", "ordinal"),
                        ("Centroid-based", "centroid"),
                        ("Emotion Wheel (GoEmotions)", "emotion_wheel"),
                    ],
                    value="paper_shuffle",
                    label="Noise Type"
                )
                
                noise_rate = gr.Slider(0, 1, value=0.2, step=0.05, label="Noise Rate")
                noise_seed = gr.Number(value=42, label="Random Seed", precision=0)
                
                with gr.Accordion("Advanced Parameters", open=False):
                    gamma = gr.Slider(0, 5, value=1.0, step=0.1, label="Gamma (Ordinal/Emotion)")
                    tau = gr.Slider(0.01, 1, value=0.05, step=0.01, label="Tau (Centroid)")
                
                apply_noise_btn = gr.Button("🎯 Apply Noise", variant="primary")
                reset_noise_btn = gr.Button("↩️ Reset to Clean", variant="secondary")
                
                gr.Markdown("### Noise Analysis")
                transition_matrix = gr.Plot(label="Transition Matrix")
                noise_stats = gr.Dataframe(label="Per-Class Noise Rates", interactive=False)
                
            with gr.Column(scale=1):
                gr.Markdown("### Before/After Comparison")
                
                before_after_table = gr.Dataframe(
                    label="Label Changes",
                    interactive=False,
                    wrap=True
                )
                
                noise_dist_plot = gr.Plot(label="Noise Distribution")
                
                gr.Markdown("### Paper Noise Settings")
                paper_noise_table = gr.Dataframe(
                    label="Paper Configurations",
                    interactive=False
                )
                
    return {
        "noise_type": noise_type,
        "noise_rate": noise_rate,
        "noise_seed": noise_seed,
        "gamma": gamma,
        "tau": tau,
        "apply_noise_btn": apply_noise_btn,
        "reset_noise_btn": reset_noise_btn,
        "transition_matrix": transition_matrix,
        "noise_stats": noise_stats,
        "before_after_table": before_after_table,
        "noise_dist_plot": noise_dist_plot,
        "paper_noise_table": paper_noise_table,
    }


def create_classic_tab():
    """Classic ML models tab."""
    with gr.Tab("📈 Classic ML", elem_classes=["lane-tab"]):
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### Model Selection")
                
                model_group = gr.CheckboxGroup(
                    choices=[
                        "Naive Bayes", "Logistic Regression", "Logistic Regression (SAGA)",
                        "Linear SVM", "SGD SVM", "KNN", 
                        "Decision Tree", "Random Forest",
                        "XGBoost (GPU)", "LightGBM (GPU)", "CatBoost (GPU)"
                    ],
                    value=["Naive Bayes", "Logistic Regression", "Linear SVM"],
                    label="Models to Train"
                )
                
                tfidf_config = gr.Accordion("TF-IDF Configuration", open=False)
                with tfidf_config:
                    ngram_min = gr.Number(value=1, label="Min N-gram", precision=0)
                    ngram_max = gr.Number(value=2, label="Max N-gram", precision=0)
                    max_features = gr.Number(value=50000, label="Max Features", precision=0)
                    min_df = gr.Number(value=1, label="Min Document Freq", precision=0)
                    sublinear_tf = gr.Checkbox(value=True, label="Sublinear TF")
                
                tune_hparams = gr.Checkbox(value=True, label="Tune Hyperparameters")
                cv_folds = gr.Number(value=3, label="CV Folds", precision=0)
                
                gr.Markdown("### Experiment Settings")
                noise_rates = gr.Textbox(value="0, 0.1, 0.2, 0.4", label="Noise Rates (comma-separated)")
                seeds = gr.Textbox(value="0, 1, 2", label="Seeds (comma-separated)")
                
                run_classic_btn = gr.Button("🚀 Run Classic Baselines", variant="primary", size="lg")
                stop_classic_btn = gr.Button("⏹️ Stop", variant="secondary")
                
            with gr.Column(scale=2):
                gr.Markdown("### Results")
                
                classic_progress = gr.Textbox(label="Progress", lines=8, interactive=False)
                
                with gr.Tabs():
                    with gr.Tab("Summary Table"):
                        classic_summary = gr.Dataframe(
                            label="Results Summary (Mean ± SD)",
                            interactive=False
                        )
                    
                    with gr.Tab("Detailed Results"):
                        classic_detailed = gr.Dataframe(
                            label="All Runs",
                            interactive=False
                        )
                    
                    with gr.Tab("Visualization"):
                        classic_plot = gr.Plot(label="Performance vs Noise")
                    
                    with gr.Tab("Confusion Matrices"):
                        classic_cm_plot = gr.Plot(label="Confusion Matrices")
                        
    return {
        "model_group": model_group,
        "ngram_min": ngram_min,
        "ngram_max": ngram_max,
        "max_features": max_features,
        "min_df": min_df,
        "sublinear_tf": sublinear_tf,
        "tune_hparams": tune_hparams,
        "cv_folds": cv_folds,
        "noise_rates": noise_rates,
        "seeds": seeds,
        "run_classic_btn": run_classic_btn,
        "stop_classic_btn": stop_classic_btn,
        "classic_progress": classic_progress,
        "classic_summary": classic_summary,
        "classic_detailed": classic_detailed,
        "classic_plot": classic_plot,
        "classic_cm_plot": classic_cm_plot,
    }


def create_neural_tab():
    """Neural models tab."""
    with gr.Tab("🧠 Neural Models", elem_classes=["lane-tab"]):
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### Model Architecture")
                
                neural_model = gr.Dropdown(
                    choices=[
                        ("LSTM", "lstm"),
                        ("GRU", "gru"),
                        ("RNN", "rnn"),
                        ("CNN (Kim 2014)", "cnn"),
                        ("MLP (FastText-style)", "mlp"),
                        ("Self-Attention", "self_attention"),
                    ],
                    value="lstm",
                    label="Model Type"
                )
                
                with gr.Accordion("Architecture Parameters", open=True):
                    embed_dim = gr.Number(value=128, label="Embedding Dim", precision=0)
                    hidden_dim = gr.Number(value=256, label="Hidden Dim", precision=0)
                    num_layers = gr.Number(value=2, label="Num Layers", precision=0)
                    dropout = gr.Slider(0, 0.5, value=0.3, step=0.05, label="Dropout")
                    bidirectional = gr.Checkbox(value=True, label="Bidirectional")
                    max_length = gr.Number(value=256, label="Max Sequence Length", precision=0)
                
                gr.Markdown("### Training Configuration")
                epochs = gr.Number(value=10, label="Epochs", precision=0)
                batch_size = gr.Number(value=32, label="Batch Size", precision=0)
                learning_rate = gr.Number(value=2e-3, label="Learning Rate")
                weight_decay = gr.Number(value=0.01, label="Weight Decay")
                
                with gr.Accordion("Advanced Training", open=False):
                    mixed_precision = gr.Checkbox(value=True, label="Mixed Precision (FP16)")
                    grad_accum = gr.Number(value=1, label="Gradient Accumulation", precision=0)
                    max_grad_norm = gr.Number(value=1.0, label="Max Grad Norm")
                    lr_scheduler = gr.Dropdown(
                        choices=["linear", "cosine", "constant"],
                        value="linear",
                        label="LR Scheduler"
                    )
                    warmup_ratio = gr.Slider(0, 0.5, value=0.1, step=0.05, label="Warmup Ratio")
                    early_stop_patience = gr.Number(value=5, label="Early Stop Patience", precision=0)
                
                gr.Markdown("### Hardware")
                device = gr.Dropdown(
                    choices=[("Auto", "auto"), ("CUDA", "cuda"), ("CPU", "cpu")],
                    value="auto",
                    label="Device"
                )
                
                run_neural_btn = gr.Button("🚀 Train Neural Model", variant="primary", size="lg")
                
            with gr.Column(scale=1):
                gr.Markdown("### Training Monitor")
                
                neural_progress = gr.Textbox(label="Training Log", lines=12, interactive=False)
                
                with gr.Tabs():
                    with gr.Tab("Loss Curves"):
                        loss_plot = gr.Plot(label="Training/Validation Loss")
                    
                    with gr.Tab("Metrics"):
                        metrics_plot = gr.Plot(label="Metrics over Epochs")
                    
                    with gr.Tab("Final Results"):
                        neural_results = gr.Dataframe(label="Test Metrics", interactive=False)
                        neural_cm = gr.Plot(label="Confusion Matrix")
                        
    return {
        "neural_model": neural_model,
        "embed_dim": embed_dim,
        "hidden_dim": hidden_dim,
        "num_layers": num_layers,
        "dropout": dropout,
        "bidirectional": bidirectional,
        "max_length": max_length,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "mixed_precision": mixed_precision,
        "grad_accum": grad_accum,
        "max_grad_norm": max_grad_norm,
        "lr_scheduler": lr_scheduler,
        "warmup_ratio": warmup_ratio,
        "early_stop_patience": early_stop_patience,
        "device": device,
        "run_neural_btn": run_neural_btn,
        "neural_progress": neural_progress,
        "loss_plot": loss_plot,
        "metrics_plot": metrics_plot,
        "neural_results": neural_results,
        "neural_cm": neural_cm,
    }


def create_lane_tab():
    """LANE algorithm tab."""
    with gr.Tab("🎯 LANE Algorithm", elem_classes=["lane-tab"]):
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### LANE Configuration")
                
                lane_variant = gr.Dropdown(
                    choices=[
                        ("LANE (Full)", "lane"),
                        ("LANE-Sim (AUM weights)", "lane_sim"),
                        ("LANE-ALM (No weighting)", "lane_alm"),
                        ("AUM-Drop (Simplified)", "aum_drop"),
                        ("Cross-Entropy Baseline", "ce"),
                    ],
                    value="lane",
                    label="Variant"
                )
                
                lane_backbone = gr.Dropdown(
                    choices=[
                        ("LSTM", "lstm"),
                        ("GRU", "gru"),
                        ("CNN", "cnn"),
                        ("Self-Attention", "self_attention"),
                    ],
                    value="lstm",
                    label="Backbone"
                )
                
                with gr.Accordion("LANE-Specific Parameters", open=True):
                    weight_fn = gr.Dropdown(
                        choices=[("Gaussian (Paper)", "gauss"), ("Sigmoid", "sigmoid"), ("Linear", "linear")],
                        value="gauss",
                        label="Weight Function"
                    )
                    sim_source = gr.Dropdown(
                        choices=[("Learned (Paper)", "learned"), ("Centroid", "centroid"), ("Uniform", "uniform")],
                        value="learned",
                        label="Similarity Source"
                    )
                    stat_scope = gr.Dropdown(
                        choices=[("Batch", "batch"), ("Epoch", "epoch"), ("Historical", "historical")],
                        value="batch",
                        label="ALM Statistics Scope"
                    )
                    aug_factor = gr.Number(value=1, label="Augmented Copies", precision=0)
                    temperature = gr.Number(value=0.1, label="Contrastive Temperature")
                    scl_weight = gr.Number(value=1.0, label="Contrastive Weight")
                    w_min = gr.Number(value=0.05, label="Weight Floor")
                    warmup_epochs = gr.Number(value=0, label="Warmup Epochs", precision=0)
                    aum_drop_after = gr.Number(value=2, label="AUM Drop After Epoch", precision=0)
                
                gr.Markdown("### Shared Training Config")
                lane_epochs = gr.Number(value=10, label="Epochs", precision=0)
                lane_batch_size = gr.Number(value=32, label="Batch Size", precision=0)
                lane_lr = gr.Number(value=2e-3, label="Learning Rate")
                lane_device = gr.Dropdown(
                    choices=[("Auto", "auto"), ("CUDA", "cuda"), ("CPU", "cpu")],
                    value="auto",
                    label="Device"
                )
                
                run_lane_btn = gr.Button("🚀 Run LANE", variant="primary", size="lg")
                
            with gr.Column(scale=1):
                gr.Markdown("### LANE Training Monitor")
                
                lane_progress = gr.Textbox(label="Training Log", lines=12, interactive=False)
                
                with gr.Tabs():
                    with gr.Tab("Training Curves"):
                        lane_history_plot = gr.Plot(label="Training History")
                    
                    with gr.Tab("ALM Analysis"):
                        alm_plot = gr.Plot(label="ALM Distribution")
                        alm_weights_plot = gr.Plot(label="Sample Weights")
                    
                    with gr.Tab("Results"):
                        lane_results = gr.Dataframe(label="Test Metrics", interactive=False)
                        lane_cm = gr.Plot(label="Confusion Matrix")
                        
    return {
        "lane_variant": lane_variant,
        "lane_backbone": lane_backbone,
        "weight_fn": weight_fn,
        "sim_source": sim_source,
        "stat_scope": stat_scope,
        "aug_factor": aug_factor,
        "temperature": temperature,
        "scl_weight": scl_weight,
        "w_min": w_min,
        "warmup_epochs": warmup_epochs,
        "aum_drop_after": aum_drop_after,
        "lane_epochs": lane_epochs,
        "lane_batch_size": lane_batch_size,
        "lane_lr": lane_lr,
        "lane_device": lane_device,
        "run_lane_btn": run_lane_btn,
        "lane_progress": lane_progress,
        "lane_history_plot": lane_history_plot,
        "alm_plot": alm_plot,
        "alm_weights_plot": alm_weights_plot,
        "lane_results": lane_results,
        "lane_cm": lane_cm,
    }


def create_experiment_tab():
    """Experiment runner and comparison tab."""
    with gr.Tab("🧪 Experiments", elem_classes=["lane-tab"]):
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### Experiment Configuration")
                
                exp_name = gr.Textbox(value="lane_experiment", label="Experiment Name")
                exp_description = gr.Textbox(label="Description", lines=2)
                
                gr.Markdown("### Comparison Settings")
                compare_models = gr.CheckboxGroup(
                    choices=[
                        "CE Baseline", "LANE", "LANE-Sim", "LANE-ALM", "AUM-Drop",
                        "Naive Bayes", "Logistic Regression", "Linear SVM",
                        "XGBoost", "LightGBM", "LSTM", "GRU", "CNN"
                    ],
                    value=["CE Baseline", "LANE", "Logistic Regression"],
                    label="Models to Compare"
                )
                
                compare_noise_rates = gr.Textbox(value="0, 0.2, 0.4", label="Noise Rates")
                compare_seeds = gr.Textbox(value="0, 1, 2, 3, 4", label="Seeds")
                compare_noise_type = gr.Dropdown(
                    choices=["paper_shuffle", "symmetric", "ordinal", "centroid", "emotion_wheel"],
                    value="paper_shuffle",
                    label="Noise Type"
                )
                
                gr.Markdown("### Tracking")
                track_with = gr.Dropdown(
                    choices=["Local", "Weights & Biases", "MLflow"],
                    value="Local",
                    label="Tracking Backend"
                )
                
                run_experiment_btn = gr.Button("🚀 Run Experiment", variant="primary", size="lg")
                
            with gr.Column(scale=1):
                gr.Markdown("### Experiment Progress")
                exp_progress = gr.Textbox(label="Progress Log", lines=10, interactive=False)
                
                gr.Markdown("### Results Comparison")
                
                with gr.Tabs():
                    with gr.Tab("Leaderboard"):
                        leaderboard = gr.Dataframe(label="Model Rankings", interactive=False)
                    
                    with gr.Tab("Noise Robustness"):
                        robustness_plot = gr.Plot(label="Performance vs Noise Rate")
                    
                    with gr.Tab("Statistical Significance"):
                        significance_plot = gr.Plot(label="Pairwise Comparisons")
                    
                    with gr.Tab("Paper Comparison"):
                        paper_comparison = gr.Dataframe(label="vs Paper Results", interactive=False)
                        
    return {
        "exp_name": exp_name,
        "exp_description": exp_description,
        "compare_models": compare_models,
        "compare_noise_rates": compare_noise_rates,
        "compare_seeds": compare_seeds,
        "compare_noise_type": compare_noise_type,
        "track_with": track_with,
        "run_experiment_btn": run_experiment_btn,
        "exp_progress": exp_progress,
        "leaderboard": leaderboard,
        "robustness_plot": robustness_plot,
        "significance_plot": significance_plot,
        "paper_comparison": paper_comparison,
    }


def create_results_tab():
    """Results management and export tab."""
    with gr.Tab("📁 Results", elem_classes=["lane-tab"]):
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### Experiment History")
                
                refresh_results = gr.Button("🔄 Refresh", variant="secondary")
                
                experiment_list = gr.Dataframe(
                    label="Saved Experiments",
                    headers=["ID", "Name", "Dataset", "Model", "Best Metric", "Time", "Status"],
                    interactive=False
                )
                
                gr.Markdown("### Actions")
                load_exp_btn = gr.Button("📂 Load Experiment", variant="primary")
                export_exp_btn = gr.Button("📤 Export", variant="secondary")
                delete_exp_btn = gr.Button("🗑️ Delete", variant="stop")
                
            with gr.Column(scale=1):
                gr.Markdown("### Experiment Details")
                
                exp_detail = gr.Markdown("Select an experiment to view details.")
                
                with gr.Tabs():
                    with gr.Tab("Config"):
                        exp_config = gr.Code(label="Configuration", language="json")
                    
                    with gr.Tab("Metrics"):
                        exp_metrics = gr.Dataframe(label="Metrics", interactive=False)
                    
                    with gr.Tab("History"):
                        exp_history = gr.Plot(label="Training History")
                    
                    with gr.Tab("Artifacts"):
                        exp_artifacts = gr.File(label="Download Artifacts")
                        
    return {
        "refresh_results": refresh_results,
        "experiment_list": experiment_list,
        "load_exp_btn": load_exp_btn,
        "export_exp_btn": export_exp_btn,
        "delete_exp_btn": delete_exp_btn,
        "exp_detail": exp_detail,
        "exp_config": exp_config,
        "exp_metrics": exp_metrics,
        "exp_history": exp_history,
        "exp_artifacts": exp_artifacts,
    }


def create_analysis_tab():
    """Dataset analysis and exploration tab."""
    with gr.Tab("🔍 Analysis", elem_classes=["lane-tab"]):
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### Analysis Tools")
                
                analysis_type = gr.Dropdown(
                    choices=[
                        "Label Distribution",
                        "Text Length Analysis",
                        "Vocabulary Analysis",
                        "Class Similarity (Centroids)",
                        "Noise Transition Analysis",
                        "Embedding Visualization (t-SNE/UMAP)",
                        "Dataset Difficulty Analysis",
                        "Paper Reproduction Check",
                    ],
                    value="Label Distribution",
                    label="Analysis Type"
                )
                
                run_analysis_btn = gr.Button("🔬 Run Analysis", variant="primary")
                
                gr.Markdown("### Quick Stats")
                quick_stats = gr.Dataframe(label="Dataset Statistics", interactive=False)
                
            with gr.Column(scale=1):
                gr.Markdown("### Analysis Results")
                
                analysis_plot = gr.Plot(label="Visualization")
                analysis_table = gr.Dataframe(label="Results", interactive=False)
                analysis_text = gr.Markdown("")
                
    return {
        "analysis_type": analysis_type,
        "run_analysis_btn": run_analysis_btn,
        "quick_stats": quick_stats,
        "analysis_plot": analysis_plot,
        "analysis_table": analysis_table,
        "analysis_text": analysis_text,
    }


def build_ui():
    """Build the complete Gradio UI."""
    with gr.Blocks(
        title="LANE Lab - NLP Toolkit",
        theme=gr.themes.Soft(
            primary_hue="blue",
            secondary_hue="slate",
            neutral_hue="slate",
            font=["Inter", "system-ui", "sans-serif"],
            font_mono=["JetBrains Mono", "Fira Code", "monospace"],
        ),
        css=CSS,
        elem_classes=["lane-container"]
    ) as demo:
        # Header
        create_header()
        
        # State
        state = gr.State({
            "dataset": None,
            "data_splits": None,
            "clean_labels": None,
            "noisy_labels": None,
            "noise_info": None,
            "class_names": None,
            "current_experiment": None,
        })
        
        # Main tabs
        with gr.Tabs():
            dataset_ui = create_dataset_tab()
            noise_ui = create_noise_tab()
            classic_ui = create_classic_tab()
            neural_ui = create_neural_tab()
            lane_ui = create_lane_tab()
            experiment_ui = create_experiment_tab()
            results_ui = create_results_tab()
            analysis_ui = create_analysis_tab()
        
        # Footer
        gr.HTML("""
        <div style="text-align: center; padding: 24px; color: #64748b; border-top: 1px solid #e2e8f0; margin-top: 24px;">
            <p>LANE Lab — Built for the LANE: Learning with Noisy Labels Using Label-Aware Margins paper (ICLR 2026)</p>
            <p style="font-size: 0.85rem;">Sosea & Caragea | University of Mazandaran NLP Course</p>
        </div>
        """)
        
    return demo, state, {
        **dataset_ui, **noise_ui, **classic_ui, **neural_ui,
        **lane_ui, **experiment_ui, **results_ui, **analysis_ui
    }


if __name__ == "__main__":
    demo, state, components = build_ui()
    demo.queue().launch(server_port=7860, share=False)