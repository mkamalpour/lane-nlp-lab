"""
Models module for NLP Lab.
"""
from .classic import (
    ClassicTextClassifier,
    CLASSIC_MODEL_CONFIGS,
    GPU_MODEL_CONFIGS,
    ALL_MODEL_CONFIGS,
    run_classic_baselines,
    get_available_models,
)

from .neural import (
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
)

from .lane import (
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

__all__ = [
    # Classic
    "ClassicTextClassifier",
    "CLASSIC_MODEL_CONFIGS",
    "GPU_MODEL_CONFIGS", 
    "ALL_MODEL_CONFIGS",
    "run_classic_baselines",
    "get_available_models",
    # Neural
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
    # LANE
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
]
