"""
NLP Lab - Text classification and label-noise experiments.

This package provides:
- Dataset management (10 LANE paper datasets + 20+ additional NLP datasets)
- Classic ML models (Naive Bayes, Logistic Regression, SVM, RF, XGBoost, LightGBM, CatBoost)
- Neural models (RNN, LSTM, GRU, CNN, MLP, Self-Attention)
- LANE algorithm implementation with all variants
- GPU-optimized training with mixed precision
- Experiment tracking and reproducibility
- Smart caching with deduplication and compression
- Comprehensive Gradio UI for analysis and experimentation
"""

__version__ = "1.0.0"
__author__ = "NLP Lab Team"

# Main modules
from .data import (
    DatasetInfo,
    LANE_DATASETS,
    ADDITIONAL_DATASETS,
    ALL_DATASETS,
    DatasetDownloader,
    DatasetLoader,
    get_dataset_info,
    list_datasets,
    download_dataset,
    load_dataset_splits,
    download_all_lane,
    make_noisy_labels,
    get_flip_matrix,
    analyze_noise_transition,
    apply_paper_noise,
    PAPER_NOISE_SETTINGS,
)

from .models import (
    # Classic
    ClassicTextClassifier,
    CLASSIC_MODEL_CONFIGS,
    GPU_MODEL_CONFIGS,
    ALL_MODEL_CONFIGS,
    run_classic_baselines,
    get_available_models,
    # Neural
    NeuralModelConfig,
    EmbeddingLayer,
    RNNClassifier,
    CNNClassifier,
    MLPClassifier,
    SelfAttentionClassifier,
    LSTMWithAttentionClassifier,
    AttentionPooling,
    create_model,
    get_model_config,
    # LANE
    LANEConfig,
    LANEModel,
    AuxiliaryNet,
    LANETrainer,
    label_aware_supcon_loss,
    compute_margin,
    compute_label_aware_margin,
    compute_weight,
    create_lane_model,
    run_lane_experiment,
)

from .training import (
    TrainingConfig,
    get_device,
    set_seed,
    create_optimizer,
    create_scheduler,
    EarlyStopping,
    mixed_precision_context,
    Trainer,
    create_dataloaders,
    compute_classification_metrics,
)

from .experiments import (
    ExperimentConfig,
    ExperimentResult,
    ExperimentTracker,
    ExperimentRunner,
    run_classic_experiment,
    run_lane_experiment as run_tracked_lane_experiment,
    run_comparison_experiment,
)

from .utils import (
    CacheManager,
    CacheEntry,
    get_cache_manager,
    cache_dataset,
    get_cached_dataset,
    cache_model,
    get_cached_model,
    cache_result,
)

__all__ = [
    # Data
    "DatasetInfo",
    "LANE_DATASETS",
    "ADDITIONAL_DATASETS",
    "ALL_DATASETS",
    "DatasetDownloader",
    "DatasetLoader",
    "get_dataset_info",
    "list_datasets",
    "download_dataset",
    "load_dataset_splits",
    "download_all_lane",
    "make_noisy_labels",
    "get_flip_matrix",
    "analyze_noise_transition",
    "apply_paper_noise",
    "PAPER_NOISE_SETTINGS",
    # Models - Classic
    "ClassicTextClassifier",
    "CLASSIC_MODEL_CONFIGS",
    "GPU_MODEL_CONFIGS",
    "ALL_MODEL_CONFIGS",
    "run_classic_baselines",
    "get_available_models",
    # Models - Neural
    "NeuralModelConfig",
    "EmbeddingLayer",
    "RNNClassifier",
    "CNNClassifier",
    "MLPClassifier",
    "SelfAttentionClassifier",
    "LSTMWithAttentionClassifier",
    "AttentionPooling",
    "create_model",
    "get_model_config",
    # Models - LANE
    "LANEConfig",
    "LANEModel",
    "AuxiliaryNet",
    "LANETrainer",
    "label_aware_supcon_loss",
    "compute_margin",
    "compute_label_aware_margin",
    "compute_weight",
    "create_lane_model",
    "run_lane_experiment",
    # Training
    "TrainingConfig",
    "get_device",
    "set_seed",
    "create_optimizer",
    "create_scheduler",
    "EarlyStopping",
    "mixed_precision_context",
    "Trainer",
    "create_dataloaders",
    "compute_classification_metrics",
    # Experiments
    "ExperimentConfig",
    "ExperimentResult",
    "ExperimentTracker",
    "ExperimentRunner",
    "run_classic_experiment",
    "run_tracked_lane_experiment",
    "run_comparison_experiment",
    # Utils
    "CacheManager",
    "CacheEntry",
    "get_cache_manager",
    "cache_dataset",
    "get_cached_dataset",
    "cache_model",
    "get_cached_model",
    "cache_result",
]


def print_banner():
    """Print NLP Lab banner."""
    banner = """
    ╔══════════════════════════════════════════════════════════════╗
    ║                    🔬 NLP Lab v1.0.0                        ║
    ║  Learning with Noisy Labels Using Label-Aware Margins       ║
    ║  Comprehensive NLP Toolkit for Text Classification          ║
    ╠══════════════════════════════════════════════════════════════╣
    ║  📊 10 LANE Paper Datasets + 20+ Additional NLP Datasets   ║
    ║  🤖 15+ Models: Classic ML + Neural + LANE Variants         ║
    ║  ⚡ GPU Optimized: Mixed Precision, Multi-GPU, Compilation  ║
    ║  📈 Experiment Tracking: Local, W&B, MLflow                 ║
    ║  💾 Smart Cache: Deduplication, Compression, Prefetching    ║
    ║  🎨 Multi-tab UI: Dataset Analysis, Training, Experiments   ║
    ╚══════════════════════════════════════════════════════════════╝
    """
    print(banner)


def quick_start():
    """Quick start guide."""
    guide = """
    QUICK START:
    ------------
    1. Download datasets:
       python scripts/download_datasets.py
    
    2. Launch UI:
       python app.py
       # Then open http://localhost:7860
    
    3. Run experiment programmatically:
       from nlp_lab import *
       
       # Load dataset
       data = load_dataset_splits("sst5")
       
       # Apply paper noise
       noisy_labels, rate = apply_paper_noise("sst5", data["train"]["texts"], 
                                               data["train"]["labels"], 5, "ordinal")
       
       # Train LANE
       config = LANEConfig(variant="lane", backbone="lstm", epochs=10)
       result = run_lane_experiment(config, ...)
    
    4. Check cache:
       from nlp_lab.utils import get_cache_manager
       cache = get_cache_manager()
       print(cache.get_stats())
    """
    print(guide)
