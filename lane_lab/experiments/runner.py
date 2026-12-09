"""
Unified experiment runner with tracking, logging, and reproducibility.
"""
import json
import time
import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple, Callable
from dataclasses import dataclass, asdict, field
from datetime import datetime
import numpy as np
import pandas as pd
import logging
import uuid

from lane_lab.utils.paths import RESULTS_DIR

logger = logging.getLogger(__name__)


@dataclass
class ExperimentConfig:
    """Complete experiment configuration."""
    # Experiment metadata
    experiment_name: str = "lane_experiment"
    experiment_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    description: str = ""
    tags: List[str] = field(default_factory=list)
    
    # Dataset
    dataset_name: str = "sst5"
    dataset_config: Dict[str, Any] = field(default_factory=dict)
    
    # Noise
    noise_config: Dict[str, Any] = field(default_factory=dict)
    
    # Model
    model_type: str = "lane"  # lane, classic, neural
    model_config: Dict[str, Any] = field(default_factory=dict)
    
    # Training
    training_config: Dict[str, Any] = field(default_factory=dict)
    
    # Hardware
    device: str = "auto"
    mixed_precision: bool = True
    num_workers: int = 4
    
    # Reproducibility
    seed: int = 42
    deterministic: bool = True
    
    # Tracking
    track_with: str = "local"  # local, wandb, mlflow
    wandb_project: Optional[str] = None
    wandb_entity: Optional[str] = None
    
    # Output
    output_dir: str = str(RESULTS_DIR)
    save_predictions: bool = True
    save_model: bool = False
    save_confusion_matrix: bool = True


@dataclass
class ExperimentResult:
    """Experiment results."""
    experiment_id: str
    experiment_name: str
    config: ExperimentConfig
    metrics: Dict[str, float]
    history: List[Dict[str, Any]]
    predictions: Optional[Dict[str, np.ndarray]] = None
    confusion_matrix: Optional[np.ndarray] = None
    training_time: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    git_commit: Optional[str] = None
    hardware_info: Dict[str, Any] = field(default_factory=dict)


class ExperimentTracker:
    """Track experiments locally and optionally with wandb/mlflow."""
    
    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.output_dir = Path(config.output_dir) / config.experiment_name / config.experiment_id
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize external trackers
        self.wandb_run = None
        self.mlflow_run = None
        
        if config.track_with == "wandb":
            try:
                import wandb
                self.wandb_run = wandb.init(
                    project=config.wandb_project or "lane-lab",
                    entity=config.wandb_entity,
                    name=f"{config.experiment_name}-{config.experiment_id}",
                    config=asdict(config),
                    tags=config.tags,
                )
                logger.info("Initialized Weights & Biases tracking")
            except ImportError:
                logger.warning("wandb not installed, skipping")
                
        elif config.track_with == "mlflow":
            try:
                import mlflow
                mlflow.set_experiment(config.experiment_name)
                self.mlflow_run = mlflow.start_run(run_name=f"{config.experiment_name}-{config.experiment_id}")
                mlflow.log_params(self._flatten_dict(asdict(config)))
                logger.info("Initialized MLflow tracking")
            except ImportError:
                logger.warning("mlflow not installed, skipping")
                
        # Save config locally
        self.save_config()
        
    def _flatten_dict(self, d: Dict, parent_key: str = "", sep: str = ".") -> Dict:
        """Flatten nested dict for logging."""
        items = []
        for k, v in d.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            if isinstance(v, dict):
                items.extend(self._flatten_dict(v, new_key, sep=sep).items())
            elif isinstance(v, (list, tuple)):
                items.append((new_key, str(v)))
            else:
                items.append((new_key, v))
        return dict(items)
        
    def save_config(self):
        """Save experiment config."""
        config_path = self.output_dir / "config.json"
        with open(config_path, "w") as f:
            json.dump(asdict(self.config), f, indent=2, default=str)
            
    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None):
        """Log metrics."""
        # Local logging
        metrics_path = self.output_dir / "metrics.jsonl"
        with open(metrics_path, "a") as f:
            record = {"step": step, "timestamp": datetime.now().isoformat(), **metrics}
            f.write(json.dumps(record, default=str) + "\n")
            
        # External logging
        if self.wandb_run:
            import wandb
            wandb.log(metrics, step=step)
        if self.mlflow_run:
            import mlflow
            for k, v in metrics.items():
                mlflow.log_metric(k, v, step=step)
                
    def log_artifact(self, path: Path, name: Optional[str] = None):
        """Log artifact."""
        if self.wandb_run:
            import wandb
            wandb.save(str(path))
        if self.mlflow_run:
            import mlflow
            mlflow.log_artifact(str(path))
            
    def save_result(self, result: ExperimentResult):
        """Save complete result."""
        result_path = self.output_dir / "result.json"
        with open(result_path, "w") as f:
            json.dump(asdict(result), f, indent=2, default=str)
            
        # Save predictions if available
        if result.predictions:
            pred_path = self.output_dir / "predictions.npz"
            np.savez(pred_path, **result.predictions)
            self.log_artifact(pred_path)
            
        # Save confusion matrix
        if result.confusion_matrix is not None:
            cm_path = self.output_dir / "confusion_matrix.npy"
            np.save(cm_path, result.confusion_matrix)
            self.log_artifact(cm_path)
            
        self.log_artifact(result_path)
        
    def finish(self):
        """Finish tracking."""
        if self.wandb_run:
            import wandb
            wandb.finish()
        if self.mlflow_run:
            import mlflow
            mlflow.end_run()


class ExperimentRunner:
    """Run experiments with full reproducibility."""
    
    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.tracker = ExperimentTracker(config)
        self.result = None
        
    def run(self, train_fn: Callable, **kwargs) -> ExperimentResult:
        """Run experiment with given training function."""
        # Set seeds for reproducibility
        self._set_seeds()
        
        # Capture hardware info
        hardware_info = self._get_hardware_info()
        
        # Capture git commit
        git_commit = self._get_git_commit()
        
        start_time = time.time()
        
        try:
            # Run training
            result = train_fn(config=self.config, tracker=self.tracker, **kwargs)
            
            training_time = time.time() - start_time
            
            # Create result object
            self.result = ExperimentResult(
                experiment_id=self.config.experiment_id,
                experiment_name=self.config.experiment_name,
                config=self.config,
                metrics=result.get("metrics", {}),
                history=result.get("history", []),
                predictions=result.get("predictions"),
                confusion_matrix=result.get("confusion_matrix"),
                training_time=training_time,
                git_commit=git_commit,
                hardware_info=hardware_info,
            )
            
            # Save and log
            self.tracker.save_result(self.result)
            self.tracker.log_metrics(self.result.metrics)
            
            logger.info(f"Experiment {self.config.experiment_id} completed in {training_time:.2f}s")
            logger.info(f"Metrics: {self.result.metrics}")
            
        except Exception as e:
            logger.error(f"Experiment failed: {e}")
            raise
        finally:
            self.tracker.finish()
            
        return self.result
        
    def _set_seeds(self):
        """Set all random seeds."""
        import random
        import torch
        seed = self.config.seed
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if self.config.deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            
    def _get_hardware_info(self) -> Dict[str, Any]:
        """Get hardware information."""
        import torch
        info = {
            "cpu_count": __import__("os").cpu_count(),
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
        }
        if torch.cuda.is_available():
            info["cuda_version"] = torch.version.cuda
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["gpu_memory"] = torch.cuda.get_device_properties(0).total_memory
        return info
        
    def _get_git_commit(self) -> Optional[str]:
        """Get current git commit hash."""
        try:
            import subprocess
            result = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                capture_output=True, text=True, cwd=Path.cwd()
            )
            if result.returncode == 0:
                return result.stdout.strip()[:8]
        except:
            pass
        return None


def run_classic_experiment(
    config: ExperimentConfig,
    tracker: ExperimentTracker,
    train_texts: List[str],
    train_labels: np.ndarray,
    val_texts: List[str],
    val_labels: np.ndarray,
    test_texts: List[str],
    test_labels: np.ndarray,
    noisy_labels: np.ndarray,
    class_names: List[str],
) -> Dict[str, Any]:
    """Run classic ML experiment."""
    from lane_lab.models.classic import ClassicTextClassifier, get_available_models
    
    model_key = config.model_config.get("model_key", "logistic_regression")
    tune = config.model_config.get("tune", True)
    
    clf = ClassicTextClassifier(model_key)
    clf.fit(train_texts, noisy_labels, val_texts, val_labels, tune=tune)
    
    # Evaluate
    test_metrics = clf.evaluate(test_texts, test_labels)
    val_metrics = clf.evaluate(val_texts, val_labels)
    
    # Predictions
    test_preds = clf.predict(test_texts)
    
    # Confusion matrix
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(test_labels, test_preds, labels=list(range(len(class_names))))
    
    # Log metrics
    tracker.log_metrics({f"val_{k}": v for k, v in val_metrics.items()})
    tracker.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
    
    return {
        "metrics": test_metrics,
        "history": [{"val_metrics": val_metrics, "test_metrics": test_metrics}],
        "predictions": {"test_preds": test_preds, "test_labels": test_labels},
        "confusion_matrix": cm,
    }


def run_lane_experiment(
    config: ExperimentConfig,
    tracker: ExperimentTracker,
    train_texts: List[str],
    train_labels: np.ndarray,
    val_texts: List[str],
    val_labels: np.ndarray,
    test_texts: List[str],
    test_labels: np.ndarray,
    noisy_labels: np.ndarray,
    class_names: List[str],
    tokenizer,
) -> Dict[str, Any]:
    """Run LANE experiment."""
    from lane_lab.models.lane import LANEConfig, run_lane_experiment as run_lane
    
    lane_config = LANEConfig(**config.model_config)
    
    result = run_lane(
        config=lane_config,
        train_texts=train_texts,
        train_labels=train_labels,
        val_texts=val_texts,
        val_labels=val_labels,
        test_texts=test_texts,
        test_labels=test_labels,
        noisy_labels=noisy_labels,
        tokenizer=tokenizer,
        class_names=class_names,
    )
    
    # Log metrics per epoch
    for epoch_metrics in result["history"]:
        tracker.log_metrics({f"epoch_{k}": v for k, v in epoch_metrics.items()}, 
                           step=epoch_metrics.get("epoch", 0))
    
    # Final test metrics
    test_metrics = result["test_metrics"]
    tracker.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
    
    return {
        "metrics": test_metrics,
        "history": result["history"],
        "predictions": None,  # Add if needed
        "confusion_matrix": None,
    }


def run_comparison_experiment(
    config: ExperimentConfig,
    tracker: ExperimentTracker,
    train_texts: List[str],
    train_labels: np.ndarray,
    val_texts: List[str],
    val_labels: np.ndarray,
    test_texts: List[str],
    test_labels: np.ndarray,
    class_names: List[str],
    noise_rates: List[float] = None,
    seeds: List[int] = None,
    models: List[str] = None,
) -> Dict[str, Any]:
    """Run comparison experiment across multiple models, noise rates, seeds."""
    from lane_lab.models.classic import run_classic_baselines
    from lane_lab.data.noise import make_noisy_labels
    
    if noise_rates is None:
        noise_rates = [0, 0.1, 0.2, 0.4]
    if seeds is None:
        seeds = [0, 1, 2]
    if models is None:
        models = ["naive_bayes", "logistic_regression", "linear_svm"]
        
    all_results = []
    
    for rate in noise_rates:
        for seed in seeds:
            # Apply noise
            noisy_labels, realized = make_noisy_labels(
                train_texts, train_labels, len(class_names),
                "paper_shuffle", rate, seed
            )
            
            for model_key in models:
                model_config = config.model_config.copy()
                model_config["model_key"] = model_key
                model_config["tune"] = True
                
                # Create sub-config
                sub_config = ExperimentConfig(
                    **{**asdict(config), "model_config": model_config}
                )
                
                clf = run_classic_baselines(
                    train_texts, noisy_labels,
                    val_texts, val_labels,
                    test_texts, test_labels,
                    models=[model_key],
                    noise_rates=[rate],
                    seeds=[seed],
                    tune=True,
                )
                
                # This would need refactoring - simplified for now
                pass
                
    return {"metrics": {}, "history": all_results}
