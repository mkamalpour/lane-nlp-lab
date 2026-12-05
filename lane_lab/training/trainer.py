"""
GPU-optimized training utilities for LANE Lab.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torch.cuda.amp import GradScaler, autocast
from typing import Dict, List, Optional, Any, Tuple, Callable
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
import time
import logging
from contextlib import contextmanager
import json

logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    """Training configuration."""
    epochs: int = 10
    batch_size: int = 32
    eval_batch_size: int = 64
    learning_rate: float = 2e-3
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    optimizer: str = "adamw"
    scheduler: str = "linear"
    early_stopping_patience: int = 3
    early_stopping_metric: str = "val_macro_f1"
    gradient_accumulation_steps: int = 1
    mixed_precision: bool = True
    compile_model: bool = False
    device: str = "auto"
    seed: int = 42
    logging_steps: int = 50
    eval_steps: int = 500
    save_steps: int = 500
    save_total_limit: int = 3
    output_dir: str = "results"
    gradient_checkpointing: bool = False


def get_device(device: str = "auto") -> torch.device:
    """Get the appropriate device."""
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


def set_seed(seed: int = 42):
    """Set all random seeds for reproducibility."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def create_optimizer(model: nn.Module, config: TrainingConfig) -> torch.optim.Optimizer:
    """Create optimizer based on config."""
    params = model.parameters()
    
    if config.optimizer == "adamw":
        return torch.optim.AdamW(params, lr=config.learning_rate, weight_decay=config.weight_decay)
    elif config.optimizer == "adam":
        return torch.optim.Adam(params, lr=config.learning_rate, weight_decay=config.weight_decay)
    elif config.optimizer == "sgd":
        return torch.optim.SGD(params, lr=config.learning_rate, momentum=0.9, weight_decay=config.weight_decay)
    elif config.optimizer == "adafactor":
        from transformers.optimization import Adafactor
        return Adafactor(params, lr=config.learning_rate, weight_decay=config.weight_decay)
    else:
        raise ValueError(f"Unknown optimizer: {config.optimizer}")


def create_scheduler(optimizer: torch.optim.Optimizer, config: TrainingConfig, 
                     num_training_steps: int) -> torch.optim.lr_scheduler.LRScheduler:
    """Create learning rate scheduler."""
    if config.scheduler == "linear":
        from transformers import get_linear_schedule_with_warmup
        warmup_steps = int(config.warmup_ratio * num_training_steps)
        return get_linear_schedule_with_warmup(optimizer, warmup_steps, num_training_steps)
    elif config.scheduler == "cosine":
        from transformers import get_cosine_schedule_with_warmup
        warmup_steps = int(config.warmup_ratio * num_training_steps)
        return get_cosine_schedule_with_warmup(optimizer, warmup_steps, num_training_steps)
    elif config.scheduler == "constant":
        from transformers import get_constant_schedule_with_warmup
        warmup_steps = int(config.warmup_ratio * num_training_steps)
        return get_constant_schedule_with_warmup(optimizer, warmup_steps)
    elif config.scheduler == "polynomial":
        from transformers import get_polynomial_decay_schedule_with_warmup
        warmup_steps = int(config.warmup_ratio * num_training_steps)
        return get_polynomial_decay_schedule_with_warmup(optimizer, warmup_steps, num_training_steps)
    else:
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)


class EarlyStopping:
    """Early stopping callback."""
    
    def __init__(self, patience: int = 3, metric: str = "val_macro_f1", 
                 mode: str = "max", min_delta: float = 1e-4):
        self.patience = patience
        self.metric = metric
        self.mode = mode
        self.min_delta = min_delta
        self.best_score = None
        self.counter = 0
        self.early_stop = False
        self.best_state = None
        
    def __call__(self, score: float, model: nn.Module) -> bool:
        if self.best_score is None:
            self.best_score = score
            self.best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            return False
            
        if self.mode == "max":
            improved = score > self.best_score + self.min_delta
        else:
            improved = score < self.best_score - self.min_delta
            
        if improved:
            self.best_score = score
            self.counter = 0
            self.best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                
        return self.early_stop
    
    def restore_best(self, model: nn.Module):
        """Restore best model state."""
        if self.best_state:
            model.load_state_dict(self.best_state)


@contextmanager
def mixed_precision_context(enabled: bool = True):
    """Context manager for mixed precision training."""
    if enabled and torch.cuda.is_available():
        with autocast():
            yield
    else:
        yield


class Trainer:
    """GPU-optimized trainer with mixed precision, gradient accumulation, etc."""
    
    def __init__(self, model: nn.Module, config: TrainingConfig, 
                 train_dataloader: DataLoader, eval_dataloader: DataLoader,
                 compute_metrics: Callable, device: Optional[torch.device] = None):
        self.model = model
        self.config = config
        self.train_dataloader = train_dataloader
        self.eval_dataloader = eval_dataloader
        self.compute_metrics = compute_metrics
        self.device = device or get_device(config.device)
        
        # Move model to device
        self.model.to(self.device)
        
        # Compile model if requested (PyTorch 2.0+)
        if config.compile_model and hasattr(torch, "compile"):
            self.model = torch.compile(self.model)
            
        # Setup optimizer and scheduler
        self.optimizer = create_optimizer(self.model, config)
        num_training_steps = len(train_dataloader) * config.epochs // config.gradient_accumulation_steps
        self.scheduler = create_scheduler(self.optimizer, config, num_training_steps)
        
        # Mixed precision scaler
        self.scaler = GradScaler(enabled=config.mixed_precision and self.device.type == "cuda")
        
        # Early stopping
        self.early_stopping = EarlyStopping(
            patience=config.early_stopping_patience,
            metric=config.early_stopping_metric,
            mode="max" if "f1" in config.early_stopping_metric or "acc" in config.early_stopping_metric else "min"
        )
        
        # Training state
        self.global_step = 0
        self.epoch = 0
        self.best_metrics = {}
        self.history = []
        
        # Output directory
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def train_step(self, batch: Tuple[torch.Tensor]) -> Dict[str, float]:
        """Single training step."""
        self.model.train()
        
        # Move batch to device
        batch = tuple(t.to(self.device) for t in batch)
        
        with mixed_precision_context(self.config.mixed_precision and self.device.type == "cuda"):
            # Forward pass - model should return (loss, logits) or just loss
            outputs = self.model(*batch)
            
            if isinstance(outputs, tuple):
                loss = outputs[0]
            else:
                loss = outputs
                
            # Scale loss for gradient accumulation
            loss = loss / self.config.gradient_accumulation_steps
            
        # Backward pass
        self.scaler.scale(loss).backward()
        
        # Gradient accumulation
        if (self.global_step + 1) % self.config.gradient_accumulation_steps == 0:
            # Gradient clipping
            if self.config.max_grad_norm > 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()
            self.optimizer.zero_grad()
            
        return {"loss": loss.item() * self.config.gradient_accumulation_steps}
    
    @torch.no_grad()
    def evaluate(self) -> Dict[str, float]:
        """Evaluate model on validation set."""
        self.model.eval()
        all_preds = []
        all_labels = []
        total_loss = 0.0
        num_batches = 0
        
        for batch in self.eval_dataloader:
            batch = tuple(t.to(self.device) for t in batch)
            
            with mixed_precision_context(self.config.mixed_precision and self.device.type == "cuda"):
                outputs = self.model(*batch)
                
                if isinstance(outputs, tuple):
                    loss = outputs[0]
                    logits = outputs[1] if len(outputs) > 1 else None
                else:
                    loss = outputs
                    logits = None
                    
            total_loss += loss.item()
            num_batches += 1
            
            if logits is not None:
                preds = logits.argmax(dim=-1).cpu().numpy()
            else:
                # Model returns only loss, need to call forward again
                _, logits = self.model(*batch)
                preds = logits.argmax(dim=-1).cpu().numpy()
                
            labels = batch[-1].cpu().numpy()  # Assume last element is labels
            all_preds.extend(preds)
            all_labels.extend(labels)
            
        avg_loss = total_loss / max(num_batches, 1)
        metrics = self.compute_metrics(all_labels, all_preds)
        metrics["val_loss"] = avg_loss
        
        return metrics
    
    def train(self) -> Dict[str, Any]:
        """Main training loop."""
        logger.info(f"Starting training on {self.device}")
        logger.info(f"Mixed precision: {self.config.mixed_precision and self.device.type == 'cuda'}")
        logger.info(f"Gradient accumulation steps: {self.config.gradient_accumulation_steps}")
        
        start_time = time.time()
        
        for epoch in range(self.config.epochs):
            self.epoch = epoch
            epoch_start = time.time()
            epoch_loss = 0.0
            num_batches = 0
            
            # Training loop
            for step, batch in enumerate(self.train_dataloader):
                step_metrics = self.train_step(batch)
                epoch_loss += step_metrics["loss"]
                num_batches += 1
                self.global_step += 1
                
                # Logging
                if self.global_step % self.config.logging_steps == 0:
                    logger.info(f"Step {self.global_step} | Loss: {step_metrics['loss']:.4f} | "
                               f"LR: {self.scheduler.get_last_lr()[0]:.2e}")
                    
                # Evaluation
                if self.global_step % self.config.eval_steps == 0:
                    eval_metrics = self.evaluate()
                    self.log_metrics(eval_metrics, prefix="val")
                    
                    # Early stopping check
                    stop_metric = eval_metrics.get(self.config.early_stopping_metric, 0)
                    if self.early_stopping(stop_metric, self.model):
                        logger.info(f"Early stopping triggered at step {self.global_step}")
                        self.early_stopping.restore_best(self.model)
                        break
                        
                # Save checkpoint
                if self.global_step % self.config.save_steps == 0:
                    self.save_checkpoint(f"checkpoint-{self.global_step}")
                    
            # End of epoch evaluation
            avg_epoch_loss = epoch_loss / max(num_batches, 1)
            eval_metrics = self.evaluate()
            eval_metrics["train_loss"] = avg_epoch_loss
            eval_metrics["epoch"] = epoch
            eval_metrics["epoch_time"] = time.time() - epoch_start
            
            self.log_metrics(eval_metrics, prefix="epoch")
            self.history.append(eval_metrics)
            
            # Early stopping check at epoch level
            stop_metric = eval_metrics.get(self.config.early_stopping_metric, 0)
            if self.early_stopping(stop_metric, self.model):
                logger.info(f"Early stopping triggered at epoch {epoch}")
                self.early_stopping.restore_best(self.model)
                break
                
            # Save best model
            if not self.best_metrics or eval_metrics[self.config.early_stopping_metric] > \
               self.best_metrics.get(self.config.early_stopping_metric, -float('inf')):
                self.best_metrics = eval_metrics.copy()
                self.save_checkpoint("best_model")
                
        total_time = time.time() - start_time
        logger.info(f"Training completed in {total_time:.2f}s")
        
        # Save final model
        self.save_checkpoint("final_model")
        self.save_history()
        
        return {
            "best_metrics": self.best_metrics,
            "history": self.history,
            "total_time": total_time
        }
    
    def log_metrics(self, metrics: Dict[str, float], prefix: str = ""):
        """Log metrics."""
        metric_str = " | ".join([f"{k}: {v:.4f}" for k, v in metrics.items()])
        logger.info(f"{prefix} | {metric_str}")
        
    def save_checkpoint(self, name: str):
        """Save model checkpoint."""
        path = self.output_dir / f"{name}.pt"
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "scaler_state_dict": self.scaler.state_dict(),
            "global_step": self.global_step,
            "epoch": self.epoch,
            "best_metrics": self.best_metrics,
            "config": self.config,
        }, path)
        logger.info(f"Saved checkpoint: {path}")
        
        # Clean up old checkpoints
        checkpoints = sorted(self.output_dir.glob("checkpoint-*.pt"), key=lambda x: x.stat().st_mtime)
        while len(checkpoints) > self.config.save_total_limit:
            checkpoints[0].unlink()
            checkpoints = checkpoints[1:]
            
    def save_history(self):
        """Save training history."""
        path = self.output_dir / "training_history.json"
        with open(path, "w") as f:
            json.dump(self.history, f, indent=2)


def create_dataloaders(train_data: Tuple[np.ndarray], val_data: Tuple[np.ndarray],
                       batch_size: int = 32, eval_batch_size: int = 64,
                       num_workers: int = 4, pin_memory: bool = True,
                       device: str = "cuda") -> Tuple[DataLoader, DataLoader]:
    """Create train and validation dataloaders."""
    
    train_dataset = TensorDataset(*[torch.from_numpy(d) for d in train_data])
    val_dataset = TensorDataset(*[torch.from_numpy(d) for d in val_data])
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers if device == "cuda" else 0,
        pin_memory=pin_memory and device == "cuda",
        drop_last=True,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers if device == "cuda" else 0,
        pin_memory=pin_memory and device == "cuda",
    )
    
    return train_loader, val_loader


def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, 
                                   labels: Optional[List[int]] = None) -> Dict[str, float]:
    """Compute classification metrics."""
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
    
    if labels is None:
        labels = sorted(set(y_true) | set(y_pred))
        
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "micro_f1": f1_score(y_true, y_pred, labels=labels, average="micro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0),
        "macro_precision": precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
    }
    
    # Per-class metrics
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    for i, label in enumerate(labels):
        if cm[i].sum() > 0:
            metrics[f"class_{label}_precision"] = cm[i, i] / cm[:, i].sum() if cm[:, i].sum() > 0 else 0
            metrics[f"class_{label}_recall"] = cm[i, i] / cm[i].sum()
            metrics[f"class_{label}_f1"] = 2 * metrics[f"class_{label}_precision"] * metrics[f"class_{label}_recall"] / \
                                          (metrics[f"class_{label}_precision"] + metrics[f"class_{label}_recall"]) \
                                          if (metrics[f"class_{label}_precision"] + metrics[f"class_{label}_recall"]) > 0 else 0
    
    return metrics