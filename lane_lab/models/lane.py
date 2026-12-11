"""
LANE (Label-Aware Noise Elimination) implementation with all variants.
GPU-optimized with mixed precision support.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Any, Tuple, Literal
from dataclasses import dataclass, asdict, replace
from pathlib import Path
from math import ceil
import time
import logging
from collections import defaultdict

logger = logging.getLogger(__name__)


@dataclass
class LANEConfig:
    """Configuration for LANE training."""
    variant: Literal["lane", "lane_sim", "lane_alm", "aum_drop", "ce"] = "lane"
    backbone: str = "bow"
    vocab_size: int = 30000
    num_classes: int = 5
    embed_dim: int = 128
    hidden_dim: int = 256
    epochs: int = 10
    batch_size: int = 32
    learning_rate: float = 2e-3
    weight_decay: float = 0.01
    weight_fn: Literal["gauss", "sigmoid", "linear"] = "gauss"
    sim_source: Literal["learned", "centroid", "uniform"] = "learned"
    stat_scope: Literal["batch", "epoch", "historical"] = "batch"
    aug_factor: int = 0
    temperature: float = 0.1
    scl_weight: float = 1.0
    w_min: float = 0.05
    warmup_epochs: int = 0
    aum_drop_after: int = 2
    max_length: int = 256
    seed: int = 42
    device: str = "auto"
    mixed_precision: bool = True
    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 1.0
    lr_scheduler: str = "linear"
    warmup_ratio: float = 0.1
    early_stopping_patience: int = 5
    save_best: bool = True
    num_workers: int | None = None
    trainable_bert_layers: int | None = None
    
    def __post_init__(self):
        # Auto learning rate based on backbone
        if self.learning_rate == 0:
            if self.backbone == "bow":
                self.learning_rate = 2e-3
            else:
                self.learning_rate = 3e-4


class AuxiliaryNet(nn.Module):
    """Auxiliary network for label distribution estimation."""
    
    def __init__(self, encoder: nn.Module, num_classes: int, proj_dim: int = 128):
        super().__init__()
        self.encoder = encoder
        self.dropout = nn.Dropout(0.1)
        self.cls = nn.Linear(encoder.out_dim, num_classes)
        self.proj = nn.Linear(encoder.out_dim, proj_dim)
        
    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None):
        h = self.encoder(input_ids, attention_mask)
        logits = self.cls(self.dropout(h))
        proj = F.normalize(self.proj(h), dim=-1)
        return logits, proj


class LANEModel(nn.Module):
    """Main LANE model with main and auxiliary encoders."""
    
    def __init__(self, main_encoder: nn.Module, aux_encoder: nn.Module, 
                 num_classes: int, proj_dim: int = 128, use_aux: bool = True, use_scl: bool = True):
        super().__init__()
        self.main_encoder = main_encoder
        self.aux_encoder = aux_encoder
        self.num_classes = num_classes
        self.use_aux = use_aux
        self.use_scl = use_scl
        
        self.main_drop = nn.Dropout(0.1)
        self.main_cls = nn.Linear(main_encoder.out_dim, num_classes)
        self.main_proj = nn.Linear(main_encoder.out_dim, proj_dim)
        
        if use_aux:
            self.aux_drop = nn.Dropout(0.1)
            self.aux_cls = nn.Linear(aux_encoder.out_dim, num_classes)
            self.aux_proj = nn.Linear(aux_encoder.out_dim, proj_dim)
        
    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None,
                return_features: bool = False, include_aux: bool = True):
        # Main encoder forward
        main_features = self.main_encoder(input_ids, attention_mask)
        main_logits = self.main_cls(self.main_drop(main_features))
        main_proj = F.normalize(self.main_proj(main_features), dim=-1)
        
        outputs = (main_logits, main_proj)
        
        if self.use_aux and include_aux:
            aux_features = self.aux_encoder(input_ids, attention_mask)
            aux_logits = self.aux_cls(self.aux_drop(aux_features))
            aux_proj = F.normalize(self.aux_proj(aux_features), dim=-1)
            outputs = outputs + (aux_logits, aux_proj)
            
        if return_features:
            outputs = outputs + (main_features,)
            
        return outputs


def label_aware_supcon_loss(z: torch.Tensor, w: torch.Tensor, 
                            labels: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    """
    Label-aware supervised contrastive loss (Eq. 8 in paper).
    
    Args:
        z: Projected features (batch_size, proj_dim)
        w: Auxiliary softmax weights (batch_size, num_classes)
        labels: Ground truth labels (batch_size,)
        temperature: Contrastive temperature
    """
    batch_size = z.size(0)
    device = z.device
    
    # Similarity matrix
    sim = torch.mm(z, z.t()).float() / temperature
    
    # Mask for same/different labels
    labels_expanded = labels.unsqueeze(1)  # (batch, 1)
    same_label = (labels_expanded == labels_expanded.t())  # (batch, batch)
    diff_label = ~same_label
    
    # Remove self-similarity
    eye = torch.eye(batch_size, dtype=torch.bool, device=device)
    same_label = same_label & ~eye
    
    # Log weights
    log_w = torch.log(w.clamp(min=1e-6))  # (batch, num_classes)
    w_same = log_w.gather(1, labels.unsqueeze(1))  # (batch, 1) - log w_{i, y_i}
    w_others = log_w[:, labels]  # (batch, batch) - log w_{i, y_j}
    
    # Denominator: sum over all negatives
    # We want to sum exp(w_j + sim_ij) for j where y_j != y_i
    exp_terms = (w_others + sim).masked_fill(~diff_label, -1e9)
    denom = torch.logsumexp(exp_terms, dim=1, keepdim=True)  # (batch, 1)
    
    # Numerator: w_i + sim_ii for positives
    # Actually, for each positive pair (i, j) where y_i = y_j:
    # numerator = w_{i, y_i} + sim_{ij}
    
    pos_mask = same_label.float()
    num_pos = pos_mask.sum(dim=1)
    
    # For each anchor i, compute loss over all positives j
    # L_i = -1/|P(i)| sum_{j in P(i)} [w_{i,y_i} + sim_{ij} - log sum_k exp(w_{i,y_k} + sim_{ik})]
    logits_for_pos = w_same + sim
    
    # Only keep positive pairs
    pos_logits = logits_for_pos * pos_mask
    
    # Loss per anchor
    loss_per_anchor = denom.squeeze(1) - pos_logits.sum(dim=1) / num_pos.clamp(min=1)
    
    # Only compute for anchors that have at least one positive
    valid = (num_pos > 0) & diff_label.any(dim=1)
    
    if not valid.any():
        return z.sum() * 0  # Return zero loss with gradient
        
    return loss_per_anchor[valid].mean()


def compute_margin(logits: torch.Tensor, labels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute margin M = logit_y - max_{j != y} logit_j
    Returns: (margin, max_competing_idx)
    """
    batch_size, num_classes = logits.shape
    true_logits = logits.gather(1, labels.unsqueeze(1)).squeeze(1)  # (batch,)
    
    # Mask out true class
    masked_logits = logits.clone()
    masked_logits.scatter_(1, labels.unsqueeze(1), float('-inf'))
    max_competing, max_idx = masked_logits.max(dim=1)  # (batch,)
    
    margin = true_logits - max_competing
    return margin, max_idx


def compute_label_aware_margin(margin: torch.Tensor, aux_probs: torch.Tensor, 
                               competing_idx: torch.Tensor, w_min: float = 0.05) -> torch.Tensor:
    """
    Compute label-aware margin: LM = M / w_j if M < 0 else M
    where w_j is aux probability for competing class.
    """
    w_j = aux_probs.gather(1, competing_idx.unsqueeze(1)).squeeze(1).clamp(min=w_min)
    lm = torch.where(margin < 0, margin / w_j, margin)
    return lm


def compute_weight(alm: torch.Tensor, weight_fn: str = "gauss", 
                   stat_scope: str = "batch", historical_stats: Optional[Dict] = None,
                   warmup_epochs: int = 0, current_epoch: int = 0,
                   w_min: float = 0.05) -> torch.Tensor:
    """
    Compute sample weights based on ALM.
    
    Args:
        alm: Average label-aware margin per sample (batch_size,)
        weight_fn: "gauss", "sigmoid", or "linear"
        stat_scope: "batch", "epoch", or "historical"
        historical_stats: Dict with keys 'mean', 'var', 'count' for historical mode
        warmup_epochs: Number of epochs before weighting starts
        current_epoch: Current epoch number
        w_min: Minimum weight floor
    """
    if current_epoch < warmup_epochs:
        return torch.ones_like(alm)
        
    # Get statistics based on scope
    if stat_scope in {"historical", "epoch"} and historical_stats is not None:
        mu = historical_stats['mean']
        var = alm.new_tensor(historical_stats['var'])
    else:
        # Use current batch/epoch statistics
        negative_alm = alm[alm < 0]
        if len(negative_alm) < 2:
            return torch.ones_like(alm)
        mu = negative_alm.mean()
        var = negative_alm.var(unbiased=False)
    
    # Only weight samples with ALM < 0 AND ALM < mu
    mask = (alm < 0) & (alm < mu)
    weights = torch.ones_like(alm)
    
    if mask.any():
        alm_masked = alm[mask]
        std = torch.sqrt(var + 1e-8)
        
        if weight_fn == "gauss":
            # Gaussian: exp(-(alm - mu)^2 / (2 * var))
            weights[mask] = torch.exp(-(alm_masked - mu) ** 2 / (2 * var + 1e-8))
        elif weight_fn == "sigmoid":
            # Sigmoid: 2 * sigmoid(2 * (alm - mu) / std), clamped to 1
            weights[mask] = torch.clamp(2 * torch.sigmoid(2 * (alm_masked - mu) / std), max=1.0)
        elif weight_fn == "linear":
            # Linear: 1 + (alm - mu) / (2 * std), clamped to [0, 1]
            weights[mask] = torch.clamp(1 + (alm_masked - mu) / (2 * std), 0, 1)
        else:
            weights[mask] = 1.0
            
        weights = weights.clamp(min=w_min)
        
    return weights


class LANETrainer:
    """GPU-optimized LANE trainer."""
    
    def __init__(self, config: LANEConfig, model: LANEModel,
                 train_loader, val_loader, test_loader,
                 noisy_labels: np.ndarray, clean_labels: np.ndarray,
                 class_names: List[str], val_labels=None, test_labels=None):
        self.config = config
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.noisy_labels = torch.from_numpy(noisy_labels).long()
        self.clean_labels = torch.from_numpy(clean_labels).long()
        self.class_names = class_names
        self.num_classes = config.num_classes
        
        # Device
        self.device = torch.device(config.device) if config.device != "auto" else \
                     (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
        self.model.to(self.device)
        self.noisy_labels = self.noisy_labels.to(self.device)
        self.clean_labels = self.clean_labels.to(self.device)
        if val_labels is None or test_labels is None:
            raise ValueError("Validation and test labels are required.")
        self.val_labels = torch.as_tensor(val_labels, dtype=torch.long, device=self.device)
        self.test_labels = torch.as_tensor(test_labels, dtype=torch.long, device=self.device)
        self.epoch_stats = None
        
        # Optimizer
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )
        
        # Scheduler
        num_training_steps = ceil(len(train_loader) / config.gradient_accumulation_steps) * config.epochs
        warmup_steps = int(config.warmup_ratio * num_training_steps)
        
        if config.lr_scheduler == "linear":
            from transformers import get_linear_schedule_with_warmup
            self.scheduler = get_linear_schedule_with_warmup(self.optimizer, warmup_steps, num_training_steps)
        elif config.lr_scheduler == "cosine":
            from transformers import get_cosine_schedule_with_warmup
            self.scheduler = get_cosine_schedule_with_warmup(self.optimizer, warmup_steps, num_training_steps)
        else:
            self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lambda _: 1.0)
            
        # Mixed precision
        self.scaler = torch.cuda.amp.GradScaler(enabled=config.mixed_precision and self.device.type == "cuda")
        
        # ALM tracking
        self.alm_sum = torch.zeros(len(noisy_labels), device=self.device)
        self.alm_count = torch.zeros(len(noisy_labels), device=self.device)
        self.negative_alm_sum = 0.0
        self.negative_alm_sq_sum = 0.0
        self.negative_count = 0
        
        # History
        self.history = []
        self.best_val_f1 = -1
        self.best_state = None
        self.global_step = 0
        
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        total_ce_loss = 0
        total_aux_loss = 0
        total_scl_loss = 0
        num_batches = 0
        
        # For epoch-level stats
        epoch_alm_list = []
        
        for batch_idx, (input_ids, attention_mask, indices) in enumerate(self.train_loader):
            input_ids = input_ids.to(self.device)
            attention_mask = attention_mask.to(self.device)
            indices = indices.to(self.device)
            batch_size = input_ids.size(0)
            
            # Get noisy labels for this batch
            y_noisy = self.noisy_labels[indices]
            
            # Forward pass
            with torch.cuda.amp.autocast(enabled=self.config.mixed_precision and self.device.type == "cuda"):
                # Main + auxiliary forward
                outputs = self.model(input_ids, attention_mask)
                
                if self.config.variant in ["lane", "lane_sim", "lane_alm"]:
                    main_logits, main_proj, aux_logits, aux_proj = outputs
                else:
                    main_logits, main_proj = outputs[0], outputs[1]
                    aux_logits, aux_proj = None, None
                    
                # Cross-entropy loss
                ce_loss = F.cross_entropy(main_logits, y_noisy, reduction="none")
                
                # Auxiliary loss
                aux_loss = torch.tensor(0.0, device=self.device)
                if aux_logits is not None:
                    aux_loss = F.cross_entropy(aux_logits, y_noisy)
                    
                # Compute margins and weights
                margin, competing_idx = compute_margin(main_logits.detach(), y_noisy)
                
                if self.config.variant in {"lane", "lane_alm"} and aux_proj is not None:
                    aux_probs = F.softmax(aux_logits[:batch_size].detach(), dim=1)
                    lm = compute_label_aware_margin(margin, aux_probs, competing_idx, self.config.w_min)
                else:
                    lm = margin
                    
                # Update ALM
                self.alm_sum[indices] += lm.detach()
                self.alm_count[indices] += 1
                alm = self.alm_sum[indices] / self.alm_count[indices].clamp(min=1)
                
                # Collect for epoch stats
                epoch_alm_list.append(alm.detach().cpu())
                
                # Compute weights
                if self.config.variant in ["lane", "lane_sim"]:
                    if self.config.stat_scope == "historical":
                        # Update historical stats
                        negative_mask = alm < 0
                        if negative_mask.any():
                            neg_alm = alm[negative_mask]
                            self.negative_count += len(neg_alm)
                            self.negative_alm_sum += neg_alm.sum().item()
                            self.negative_alm_sq_sum += (neg_alm ** 2).sum().item()
                            
                        historical_stats = {
                            'mean': self.negative_alm_sum / max(self.negative_count, 1),
                            'var': max(0, self.negative_alm_sq_sum / max(self.negative_count, 1) - 
                                       (self.negative_alm_sum / max(self.negative_count, 1)) ** 2)
                        } if self.negative_count > 1 else None
                    elif self.config.stat_scope == "epoch":
                        historical_stats = self.epoch_stats
                    else:
                        historical_stats = None
                        
                    weights = compute_weight(
                        alm, self.config.weight_fn, self.config.stat_scope,
                        historical_stats, self.config.warmup_epochs, epoch, self.config.w_min
                    )
                elif self.config.variant == "aum_drop":
                    # AUM drop: hard drop samples with negative average margin
                    if epoch > self.config.aum_drop_after:
                        avg_margin = self.alm_sum[indices] / self.alm_count[indices].clamp(min=1)
                        keep_mask = avg_margin >= 0
                        if not keep_mask.any():
                            # All dropped, skip batch
                            continue
                        ce_loss = ce_loss[keep_mask]
                        y_noisy = y_noisy[keep_mask]
                        main_logits = main_logits[keep_mask]
                        weights = torch.ones_like(ce_loss)
                    else:
                        weights = torch.ones_like(ce_loss)
                else:
                    # CE or LANE-alm (no weighting)
                    weights = torch.ones_like(ce_loss)
                    
                # Weighted CE loss
                weighted_ce = (weights * ce_loss).mean()
                
                # Contrastive loss
                scl_loss = torch.tensor(0.0, device=self.device)
                if self.config.scl_weight > 0 and aux_proj is not None:
                    # Use main projection and aux weights for contrastive
                    z = main_proj[:batch_size]
                    w = F.softmax(aux_logits[:batch_size].detach(), dim=1)
                    scl_loss = label_aware_supcon_loss(z, w, y_noisy, self.config.temperature)
                    
                # Total loss
                loss = weighted_ce + aux_loss + self.config.scl_weight * scl_loss
                loss = loss / self.config.gradient_accumulation_steps
                
            # Backward
            self.scaler.scale(loss).backward()
            
            if ((batch_idx + 1) % self.config.gradient_accumulation_steps == 0
                    or batch_idx + 1 == len(self.train_loader)):
                if self.config.max_grad_norm > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                previous_scale = self.scaler.get_scale()
                self.scaler.step(self.optimizer)
                self.scaler.update()
                if self.scaler.get_scale() >= previous_scale:
                    self.scheduler.step()
                    self.global_step += 1
                self.optimizer.zero_grad()
                
            total_loss += loss.item() * self.config.gradient_accumulation_steps
            total_ce_loss += weighted_ce.item()
            total_aux_loss += aux_loss.item() if aux_loss.dim() == 0 else 0
            total_scl_loss += scl_loss.item() if scl_loss.dim() == 0 else 0
            num_batches += 1
            
        # Epoch-level stats for "epoch" scope
        if self.config.stat_scope == "epoch" and epoch_alm_list:
            all_alm = torch.cat(epoch_alm_list)
            negative_alm = all_alm[all_alm < 0]
            if len(negative_alm) >= 2:
                self.epoch_stats = {"mean": negative_alm.mean().item(),
                                    "var": negative_alm.var(unbiased=False).item()}
            else:
                self.epoch_stats = None
                
        return {
            "loss": total_loss / max(num_batches, 1),
            "ce_loss": total_ce_loss / max(num_batches, 1),
            "aux_loss": total_aux_loss / max(num_batches, 1),
            "scl_loss": total_scl_loss / max(num_batches, 1),
        }
        
    @torch.no_grad()
    def evaluate(self, loader, labels: torch.Tensor) -> Dict[str, float]:
        """Evaluate model."""
        self.model.eval()
        all_preds = []
        all_labels = []
        total_loss = 0
        num_batches = 0
        
        for input_ids, attention_mask, indices in loader:
            input_ids = input_ids.to(self.device)
            attention_mask = attention_mask.to(self.device)
            indices = indices.to(self.device)
            y_true = labels[indices].to(self.device)
            
            with torch.cuda.amp.autocast(enabled=self.config.mixed_precision and self.device.type == "cuda"):
                outputs = self.model(input_ids, attention_mask, include_aux=False)
                main_logits = outputs[0]
                loss = F.cross_entropy(main_logits, y_true)
                
            preds = main_logits.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(y_true.cpu().numpy())
            total_loss += loss.item()
            num_batches += 1
            
        from lane_lab.training.trainer import compute_classification_metrics
        metrics = compute_classification_metrics(
            np.array(all_labels), np.array(all_preds), 
            labels=list(range(self.num_classes))
        )
        metrics["loss"] = total_loss / max(num_batches, 1)
        return metrics
        
    def train(self) -> Dict[str, Any]:
        """Full training loop."""
        logger.info(f"Starting LANE training on {self.device}")
        logger.info(f"Variant: {self.config.variant}, Backbone: {self.config.backbone}")
        logger.info(f"Mixed precision: {self.config.mixed_precision and self.device.type == 'cuda'}")
        
        start_time = time.time()
        
        for epoch in range(self.config.epochs):
            epoch_start = time.time()
            
            # Train
            train_metrics = self.train_epoch(epoch)
            
            # Validate
            val_metrics = self.evaluate(self.val_loader, self.val_labels)
            val_metrics["epoch"] = epoch
            val_metrics["epoch_time"] = time.time() - epoch_start
            val_metrics.update({f"train_{k}": v for k, v in train_metrics.items()})
            
            self.history.append(val_metrics)
            
            logger.info(f"Epoch {epoch}: val_macro_f1={val_metrics['macro_f1']:.4f}, "
                       f"val_loss={val_metrics['loss']:.4f}, train_loss={train_metrics['loss']:.4f}")
            
            # Save best
            if val_metrics["macro_f1"] > self.best_val_f1:
                self.best_val_f1 = val_metrics["macro_f1"]
                self.best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                logger.info(f"New best val macro-F1: {self.best_val_f1:.4f}")
                
            # Early stopping
            if epoch - self._get_best_epoch() >= self.config.early_stopping_patience:
                logger.info(f"Early stopping at epoch {epoch}")
                break
                
        # Load best model
        if self.best_state and self.config.save_best:
            self.model.load_state_dict(self.best_state)
            
        # Final test evaluation
        test_metrics = self.evaluate(self.test_loader, self.test_labels)
        test_metrics["epoch"] = "test"
        
        total_time = time.time() - start_time
        
        # Compute ALM diagnostics
        alm = (self.alm_sum / self.alm_count.clamp(min=1)).cpu().numpy()
        noisy_mask = (self.noisy_labels.cpu().numpy() != self.clean_labels.cpu().numpy())
        
        from sklearn.metrics import roc_auc_score
        auc = roc_auc_score(noisy_mask, -alm) if noisy_mask.any() and (~noisy_mask).any() else None
        k = max(1, int(0.05 * len(alm)))
        prec_at_5 = noisy_mask[np.argsort(alm)[:k]].mean() if noisy_mask.any() else None
        
        return {
            "config": asdict(self.config),
            "history": self.history,
            "best_val_metrics": {k: v for k, v in self.history[self._get_best_epoch()].items()},
            "test_metrics": test_metrics,
            "alm": alm,
            "noisy_mask": noisy_mask,
            "alm_auc": auc,
            "precision_at_5pct": prec_at_5,
            "total_time": total_time,
        }
        
    def _get_best_epoch(self) -> int:
        if not self.history:
            return 0
        return max(range(len(self.history)), key=lambda i: self.history[i]["macro_f1"])


def create_lane_model(config: LANEConfig, backbone_factory) -> LANEModel:
    """Create LANE model with main and auxiliary encoders."""
    main_encoder = backbone_factory(config)
    with torch.random.fork_rng(devices=[]):
        aux_encoder = backbone_factory(config) if config.variant in ["lane", "lane_sim", "lane_alm"] else None
    
    if aux_encoder is None:
        # Dummy auxiliary for CE and AUM-drop
        aux_encoder = main_encoder
        
    model = LANEModel(
        main_encoder=main_encoder,
        aux_encoder=aux_encoder,
        num_classes=config.num_classes,
        proj_dim=128,
        use_aux=config.variant in ["lane", "lane_sim", "lane_alm"],
        use_scl=config.scl_weight > 0 and config.variant in ["lane", "lane_sim", "lane_alm"]
    )
    
    return model


class TransformerEncoder(nn.Module):
    def __init__(self, backbone, trainable_layers=None):
        super().__init__()
        from transformers import AutoModel

        self.encoder = AutoModel.from_pretrained(f"google-bert/{backbone}")
        self.out_dim = self.encoder.config.hidden_size
        if trainable_layers is not None:
            layers = self.encoder.encoder.layer
            if not 1 <= trainable_layers <= len(layers):
                raise ValueError(f"Choose between 1 and {len(layers)} trainable BERT layers.")
            self.encoder.requires_grad_(False)
            for layer in layers[-trainable_layers:]:
                layer.requires_grad_(True)

    def forward(self, input_ids, attention_mask):
        return self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]


class MeanEmbeddingEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.out_dim = config.embed_dim
        self.embedding = nn.Embedding(config.vocab_size, self.out_dim, padding_idx=0)

    def forward(self, input_ids, attention_mask):
        mask = attention_mask.unsqueeze(-1)
        return (self.embedding(input_ids) * mask).sum(1) / mask.sum(1).clamp(min=1)


def run_lane_experiment(config: LANEConfig, train_texts: List[str], train_labels: np.ndarray,
                       val_texts: List[str], val_labels: np.ndarray,
                       test_texts: List[str], test_labels: np.ndarray,
                       noisy_labels: np.ndarray,
                       tokenizer, class_names: List[str]) -> Dict[str, Any]:
    """Run a complete LANE experiment."""
    from lane_lab.training.trainer import set_seed

    set_seed(config.seed)
    if config.aug_factor:
        raise ValueError("Text augmentation is unavailable in this runner.")
    if config.backbone not in {"bow", "bert-base-uncased"}:
        raise ValueError("Choose bow or bert-base-uncased.")
    if tokenizer is None and config.backbone == "bert-base-uncased":
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(f"google-bert/{config.backbone}")
    if tokenizer is None:
        from sklearn.feature_extraction.text import CountVectorizer

        vectorizer = CountVectorizer(max_features=config.vocab_size - 2)
        vectorizer.fit(train_texts)
        analyze = vectorizer.build_analyzer()
        vocab = vectorizer.vocabulary_
        config = replace(config, vocab_size=len(vocab) + 2)

        def tokenizer(texts, **kwargs):
            ids = torch.zeros((len(texts), config.max_length), dtype=torch.long)
            for i, text in enumerate(texts):
                tokens = analyze(text)[:config.max_length]
                ids[i, :len(tokens)] = torch.tensor([vocab.get(token, -1) + 2 for token in tokens])
            return {"input_ids": ids, "attention_mask": ids.ne(0)}

    # Create backbone factory
    def backbone_factory(cfg):
        if cfg.backbone == "bow":
            return MeanEmbeddingEncoder(cfg)
        return TransformerEncoder(cfg.backbone, cfg.trainable_bert_layers)
    
    # Tokenize data
    def tokenize(texts):
        return tokenizer(
            texts,
            truncation=True,
            max_length=config.max_length,
            padding="max_length",
            return_tensors="pt"
        )
    
    train_enc = tokenize(train_texts)
    val_enc = tokenize(val_texts)
    test_enc = tokenize(test_texts)
    
    # Create dataloaders with indices
    train_indices = torch.arange(len(train_texts))
    val_indices = torch.arange(len(val_texts))
    test_indices = torch.arange(len(test_texts))
    
    train_dataset = torch.utils.data.TensorDataset(
        train_enc["input_ids"], train_enc["attention_mask"], train_indices
    )
    val_dataset = torch.utils.data.TensorDataset(
        val_enc["input_ids"], val_enc["attention_mask"], val_indices
    )
    test_dataset = torch.utils.data.TensorDataset(
        test_enc["input_ids"], test_enc["attention_mask"], test_indices
    )
    
    workers = config.num_workers
    if workers is None:
        workers = 4 if config.device == "cuda" else 0
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=config.batch_size, shuffle=True,
        num_workers=workers,
        pin_memory=config.device == "cuda"
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=config.batch_size * 2, shuffle=False,
        num_workers=workers,
        pin_memory=config.device == "cuda"
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=config.batch_size * 2, shuffle=False,
        num_workers=workers,
        pin_memory=config.device == "cuda"
    )
    
    # Create model
    model = create_lane_model(config, backbone_factory)
    
    # Train
    trainer = LANETrainer(
        config=config,
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        noisy_labels=noisy_labels,
        clean_labels=train_labels,
        class_names=class_names,
        val_labels=val_labels,
        test_labels=test_labels,
    )
    
    return trainer.train()
