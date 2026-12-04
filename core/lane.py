"""
LANE (Label-Aware Noise Elimination) re-implementation + ablation variants.

Follows Algorithm 1 of Sosea & Caragea (ICLR 2026) with these documented deviations
(see README): configurable backbone (fast 'bow' or any HuggingFace encoder), light
text augmentation, mean instead of sum in the losses, clamped similarity weights,
SupCon temperature 0.1, and a simplified AUM-drop baseline.
"""
import math
import os
import random
import re
import time
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score

TOKEN_RE = re.compile(r"\w+(?:'\w+)*")
VARIANTS = ["lane", "lane_sim", "lane_alm", "aum_drop", "ce"]
VARIANT_HELP = {
    "lane": "local LANE: label-aware margin, ALM weighting and label-aware SupCon",
    "lane_sim": "LANE-sim ablation: use plain AUM for weighting and retain label-aware SupCon",
    "lane_alm": "LANE-alm ablation: no weighting (lambda=1), keeps auxiliary net + SupCon",
    "aum_drop": "simplified AUM baseline: hard-drop samples whose average margin < 0",
    "ce": "plain cross-entropy fine-tuning (BASE)",
}


@dataclass
class LaneConfig:
    variant: str = "lane"
    backbone: str = "bow"          # 'bow' (fast, CPU) or a HuggingFace name e.g. bert-base-uncased
    epochs: int = 8
    batch_size: int = 32
    lr: float = 0.0                # 0 -> auto (2e-3 bow, 3e-5 transformers)
    weight_fn: str = "gauss"       # gauss (paper) | sigmoid | linear
    sim_source: str = "learned"    # learned (paper, auxiliary net) | centroid | uniform
    stat_scope: str = "batch"      # current batch | previous epoch | latest history across examples
    aug_factor: int = 1            # augmented copies per sample for SupCon positives
    temperature: float = 0.1
    scl_weight: float = 1.0
    w_min: float = 0.05            # floor for similarity weights (avoids exploding margins)
    warmup_epochs: int = 0         # epochs with lambda=1 before weighting starts
    aum_drop_after: int = 2        # aum_drop: start dropping after this epoch
    max_len: int = 64
    seed: int = 0
    device: str = "auto"
    fused_optimizer: bool = False


def validate_config(cfg):
    for name, allowed in {
        "variant": VARIANTS, "device": ("auto", "cpu", "cuda"),
        "weight_fn": ("gauss", "sigmoid", "linear"), "stat_scope": ("batch", "epoch", "historical"),
        "sim_source": ("learned", "centroid", "uniform"),
    }.items():
        if getattr(cfg, name) not in allowed:
            raise ValueError(f"Unsupported {name.replace('_', ' ')}.")
    if not cfg.backbone.strip() or min(cfg.epochs, cfg.batch_size, cfg.max_len) < 1:
        raise ValueError("Choose a backbone and positive epochs, batch size, and maximum length.")
    if min(cfg.aug_factor, cfg.warmup_epochs, cfg.aum_drop_after) < 0 or not 0 <= cfg.seed < 2**32:
        raise ValueError("Use nonnegative augmentation and epoch settings, and a seed from 0 to 4294967295.")
    if not (math.isfinite(cfg.lr) and cfg.lr >= 0 and
            math.isfinite(cfg.temperature) and cfg.temperature >= 1e-6 and
            math.isfinite(cfg.scl_weight) and cfg.scl_weight >= 0 and 0 < cfg.w_min <= 1):
        raise ValueError("Use a finite nonnegative learning rate and contrastive weight, a temperature of at least 0.000001, and a similarity floor above 0 and at most 1.")
    if cfg.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Choose Auto or CPU, or use a CUDA-enabled PyTorch environment.")


# ------------------------------------------------------------------ encoders
def build_vocab(texts, max_size=30000, min_count=2):
    c = Counter()
    for t in texts:
        c.update(TOKEN_RE.findall(t.lower()))
    vocab = {"<pad>": 0, "<unk>": 1}
    for w, n in c.most_common(max_size):
        if n >= min_count:
            vocab[w] = len(vocab)
    return vocab


class BowEncoder(nn.Module):
    """Fast bag-of-words encoder (EmbeddingBag + MLP). Lets the whole pipeline run on CPU."""
    def __init__(self, vocab, dim=128, hidden=256):
        super().__init__()
        self.vocab = vocab
        self.emb = nn.EmbeddingBag(len(vocab), dim, mode="mean")
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Dropout(0.1))
        self.out_dim = hidden

    def forward(self, texts):
        dev = self.emb.weight.device
        ids, offs, pos = [], [], 0
        for t in texts:
            toks = [self.vocab.get(w, 1) for w in TOKEN_RE.findall(t.lower())] or [1]
            offs.append(pos)
            ids.extend(toks)
            pos += len(toks)
        ids = torch.tensor(ids, dtype=torch.long, device=dev)
        offs = torch.tensor(offs, dtype=torch.long, device=dev)
        return self.mlp(self.emb(ids, offs))


class HFEncoder(nn.Module):
    def __init__(self, name, max_len=64):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer
        model_id = "google-bert/bert-base-uncased" if name == "bert-base-uncased" else name
        location = cached_model_location(model_id)
        self.tok = AutoTokenizer.from_pretrained(location)
        self.model = AutoModel.from_pretrained(location)
        self.max_len = max_len
        self.out_dim = self.model.config.hidden_size

    def tokenize(self, texts):
        dev = next(self.model.parameters()).device
        return self.tok(list(texts), padding=True, truncation=True, max_length=self.max_len,
                        return_tensors="pt").to(dev)

    def forward(self, inputs):
        tokens = inputs if isinstance(inputs, Mapping) else self.tokenize(inputs)
        return self.model(**tokens).last_hidden_state[:, 0]


def cached_model_location(model_id):
    """Resolve the default BERT snapshot in a local cache without a Hub request."""
    cache = os.environ.get("HF_HUB_CACHE")
    if model_id != "google-bert/bert-base-uncased" or not cache:
        return model_id
    directory = Path(cache) / "models--google-bert--bert-base-uncased"
    ref = directory / "refs" / "main"
    if not ref.is_file():
        return model_id
    revision = ref.read_text(encoding="utf-8").strip()
    if not re.fullmatch(r"[a-f0-9]{40}", revision):
        return model_id
    snapshot = directory / "snapshots" / revision
    files = ("config.json", "model.safetensors", "tokenizer.json")
    return str(snapshot) if all((snapshot / file).is_file() for file in files) else model_id


class Net(nn.Module):
    """Encoder + classification head (logits) + projection head (embedding for SupCon)."""
    def __init__(self, enc, n_classes, proj_dim=128):
        super().__init__()
        self.enc = enc
        self.drop = nn.Dropout(0.1)
        self.cls = nn.Linear(enc.out_dim, n_classes)
        self.proj = nn.Linear(enc.out_dim, proj_dim)

    def forward(self, texts):
        h = self.enc(texts)
        return self.cls(self.drop(h)), F.normalize(self.proj(h), dim=-1)


def make_net(cfg, vocab, K, device):
    enc = BowEncoder(vocab) if cfg.backbone == "bow" else HFEncoder(cfg.backbone, cfg.max_len)
    return Net(enc, K).to(device)


# ------------------------------------------------------------------ helpers
def augment(text, rnd, p=0.1):
    """Light EDA-style augmentation: random deletion + one random swap."""
    toks = text.split()
    if len(toks) < 4:
        return text
    kept = [t for t in toks if rnd.random() > p] or toks
    if len(kept) > 3 and rnd.random() < 0.5:
        i, j = rnd.sample(range(len(kept)), 2)
        kept[i], kept[j] = kept[j], kept[i]
    return " ".join(kept)


def lam_fn(kind, a, mu, var):
    std = torch.sqrt(var) + 1e-6
    if kind == "gauss":      # paper, Eq. 4 (truncated Gaussian on ALM < mu)
        return torch.exp(-(a - mu) ** 2 / (2 * var + 1e-8))
    if kind == "sigmoid":    # project idea: smooth logistic decay
        return torch.clamp(2 * torch.sigmoid(2 * (a - mu) / std), max=1.0)
    if kind == "linear":     # project idea: linear ramp, 0 at mu-2*std
        return torch.clamp(1 + (a - mu) / (2 * std), 0, 1)
    raise ValueError(f"unknown weight_fn {kind}")


def compute_lambda(alm_b, stat, kind):
    """Eq. 4-6: weight only samples with ALM<0 AND ALM<mu(negative ALMs); others get 1."""
    if stat.numel() < 2:
        return torch.ones_like(alm_b)
    return compute_lambda_with_moments(alm_b, stat.mean(), stat.var(unbiased=False), kind)


def compute_lambda_with_moments(alm_b, mu, var, kind):
    lam = torch.ones_like(alm_b)
    if var < 1e-12:
        return lam
    m = (alm_b < 0) & (alm_b < mu)
    if m.any():
        lam[m] = lam_fn(kind, alm_b[m], mu, var)
    return lam


def static_w(sim, K, w_min):
    """Fixed similarity weights from class centroids; closest other class -> 1."""
    W = np.ones((K, K))
    for c in range(K):
        off = [sim[c, k] for k in range(K) if k != c]
        mx = max(max(off), 1e-8) if off else 1.0
        for k in range(K):
            W[c, k] = 1.0 if k == c else max(sim[c, k] / mx, w_min)
    return torch.tensor(W, dtype=torch.float32)


def label_aware_supcon(z, w, yy, tau):
    """Eq. 8 (second term): weighted supervised contrastive loss."""
    n = z.size(0)
    sim = z @ z.t() / tau
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    same = yy[:, None] == yy[None, :]
    pos, neg = same & ~eye, ~same
    logw = torch.log(w.clamp(min=1e-6))              # n x K
    Wm = logw[:, yy]                                 # log w_{i, y_s}
    a = logw.gather(1, yy[:, None])                  # log w_{i, y_i}
    den = torch.logsumexp((Wm + sim).masked_fill(~neg, -1e9), dim=1, keepdim=True)
    term = a + sim - den
    npos = pos.sum(1)
    valid = (npos > 0) & (neg.sum(1) > 0)
    if not valid.any():
        return z.sum() * 0
    li = -(term * pos).sum(1) / npos.clamp(min=1)
    return li[valid].mean()


@torch.no_grad()
def predict(net, texts, bs=128):
    net.eval()
    out = []
    for i in range(0, len(texts), bs):
        lg, _ = net(texts[i:i + bs])
        out.append(lg.argmax(1).cpu().numpy())
    return np.concatenate(out)


def scores(y, p, labels):
    return {"acc": accuracy_score(y, p),
            "macro_f1": f1_score(y, p, labels=labels, average="macro", zero_division=0),
            "weighted_f1": f1_score(y, p, labels=labels, average="weighted", zero_division=0)}


# ------------------------------------------------------------------ training
def train_lane(cfg, data, y_noisy):
    """Generator: yields ('log', text) per epoch, then ('done', result_dict)."""
    t0 = time.time()
    validate_config(cfg)
    torch.manual_seed(cfg.seed)
    if cfg.device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(cfg.device)
    tr, va, te = data["train"], data["val"], data["test"]
    K = data["n_classes"]
    X = tr.text.tolist()
    y_clean = tr.label.values.astype(int)
    y = np.asarray(y_noisy)
    N = len(X)
    if y.shape != (N,) or not np.issubdtype(y.dtype, np.integer) or (y < 0).any() or (y >= K).any():
        raise ValueError("Expected one valid class ID per training text.")
    y = y.astype(np.int64, copy=False)
    if np.unique(y).size < 2:
        raise ValueError("At least two training classes are required after applying noise.")
    Xva, Xte = va.text.tolist(), te.text.tolist()
    yva, yte = va.label.values, te.label.values

    use_pi = cfg.variant in ("lane", "lane_sim", "lane_alm")
    use_lm = cfg.variant in ("lane", "lane_alm")
    use_w = cfg.variant in ("lane", "lane_sim")
    drop = cfg.variant == "aum_drop"
    Wst = None
    if use_lm and cfg.sim_source == "centroid":
        from .noise import class_similarity
        Wst = static_w(class_similarity(X, y, K), K, cfg.w_min).to(dev)

    vocab = build_vocab(X) if cfg.backbone == "bow" else None
    net = make_net(cfg, vocab, K, dev)
    pi = make_net(cfg, vocab, K, dev) if use_pi else None
    params = list(net.parameters()) + (list(pi.parameters()) if pi else [])
    lr = cfg.lr or (2e-3 if cfg.backbone == "bow" else 3e-5)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0 if cfg.backbone == "bow" else 0.01,
                            fused=True if cfg.fused_optimizer else None)
    total = max(cfg.epochs * math.ceil(N / cfg.batch_size), 1)
    sched = LambdaLR(opt, lambda s: max(0.0, 1 - s / total))

    lm_sum, cnt = np.zeros(N), np.zeros(N)
    use_historical_stats = use_w and cfg.stat_scope == "historical"
    negative_count, negative_sum, negative_squares = 0, 0.0, 0.0
    alive = np.ones(N, bool)
    final_w = np.ones(N)
    noisy = y != y_clean
    labels = np.arange(K)
    rng = np.random.default_rng(cfg.seed)
    rnd = random.Random(cfg.seed)
    history, best, best_state = [], None, None

    for ep in range(1, cfg.epochs + 1):
        net.train()
        if pi:
            pi.train()
        if drop and ep > cfg.aum_drop_after:
            survivors = alive & (lm_sum / np.maximum(cnt, 1) >= 0)
            if not survivors.any():
                yield "log", "AUM-drop would remove all remaining samples. Training stopped at the last completed epoch."
                break
            alive = survivors
        epoch_stat = None
        if use_w and cfg.stat_scope == "epoch":
            visited = cnt > 0
            previous = lm_sum[visited] / cnt[visited]
            epoch_stat = torch.tensor(previous[previous < 0], dtype=torch.float32, device=dev)
        order = rng.permutation(np.where(alive)[0])
        tot, nb, lam_c, lam_n = 0.0, 0, [], []
        for s in range(0, len(order), cfg.batch_size):
            idx = order[s:s + cfg.batch_size]
            B = len(idx)
            texts = [X[i] for i in idx]
            yb = torch.tensor(y[idx], device=dev)
            all_t = texts
            if use_pi and cfg.aug_factor > 0:
                all_t = texts + [augment(t, rnd) for _ in range(cfg.aug_factor) for t in texts]
            yy = yb.repeat(len(all_t) // B)
            # Both transformer encoders see the same augmented text and tokenization.
            inputs = net.enc.tokenize(all_t) if use_pi and isinstance(net.enc, HFEncoder) else all_t
            logits, z = net(inputs)
            lg = logits[:B]
            if use_pi:
                pl, _ = pi(inputs)
                w_all = F.softmax(pl, dim=1)

            with torch.no_grad():                       # margins, Eq. 1 and Eq. 3
                zl = lg.detach()
                true = zl.gather(1, yb[:, None]).squeeze(1)
                mx, j = zl.masked_fill(F.one_hot(yb, K).bool(), float("-inf")).max(1)
                M = true - mx
                if use_lm:
                    if cfg.sim_source == "learned":
                        wj = w_all[:B].detach().gather(1, j[:, None]).squeeze(1)
                    elif cfg.sim_source == "centroid":
                        wj = Wst[yb, j]
                    else:
                        wj = torch.ones_like(M)
                    LM = torch.where(M < 0, M / wj.clamp(min=cfg.w_min), M)
                else:
                    LM = M
                if use_historical_stats:
                    old_alm = lm_sum[idx] / np.maximum(cnt[idx], 1)
                    old_negative = old_alm[old_alm < 0]
                lm_sum[idx] += LM.cpu().numpy()
                cnt[idx] += 1
                updated_alm = lm_sum[idx] / cnt[idx]
                alm_b = torch.tensor(updated_alm, dtype=torch.float32, device=dev)
                lam = torch.ones_like(alm_b)
                if use_historical_stats:
                    new_negative = updated_alm[updated_alm < 0]
                    negative_count += len(new_negative) - len(old_negative)
                    negative_sum += new_negative.sum() - old_negative.sum()
                    negative_squares += np.square(new_negative).sum() - np.square(old_negative).sum()
                    if negative_count >= 2 and ep > cfg.warmup_epochs:
                        mu = negative_sum / negative_count
                        var = alm_b.new_tensor(max(0.0, negative_squares / negative_count - mu ** 2))
                        lam = compute_lambda_with_moments(alm_b, mu, var, cfg.weight_fn)
                elif use_w and ep > cfg.warmup_epochs:
                    stat = epoch_stat if epoch_stat is not None else alm_b[alm_b < 0]
                    lam = compute_lambda(alm_b, stat, cfg.weight_fn)

            loss = (lam * F.cross_entropy(lg, yb, reduction="none")).mean()   # Eq. 7
            if use_pi:
                loss = loss + F.cross_entropy(pl, yy)
                if cfg.scl_weight > 0:
                    loss = loss + cfg.scl_weight * label_aware_supcon(z, w_all, yy, cfg.temperature)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            tot += loss.detach().item() * B
            nb += B
            ln = lam.cpu().numpy()
            final_w[idx] = ln
            isn = noisy[idx]
            lam_c.extend(ln[~isn]); lam_n.extend(ln[isn])

        sv = scores(yva, predict(net, Xva, cfg.batch_size), labels)
        rec = {"epoch": ep, "loss": tot / max(nb, 1), "val_macro_f1": sv["macro_f1"],
               "mean_lambda_clean": float(np.mean(lam_c)) if lam_c else float("nan"),
               "mean_lambda_noisy": float(np.mean(lam_n)) if lam_n else float("nan"),
               "n_alive": int(alive.sum())}
        history.append(rec)
        if best is None or rec["val_macro_f1"] > best["val_macro_f1"]:
            best = dict(rec)
            best_state = {key: value.detach().to(device="cpu", copy=True)
                          for key, value in net.state_dict().items()}
        yield "log", (f"[{cfg.variant}] epoch {ep}/{cfg.epochs} loss={rec['loss']:.3f} "
                      f"val_F1={rec['val_macro_f1']:.3f} "
                      f"lambda clean/noisy={rec['mean_lambda_clean']:.2f}/{rec['mean_lambda_noisy']:.2f}")

    net.load_state_dict(best_state)
    predictions = predict(net, Xte, cfg.batch_size)
    test = scores(yte, predictions, labels)
    best.update(test_macro_f1=test["macro_f1"], test_acc=test["acc"],
                test_weighted_f1=test["weighted_f1"])
    alm = lm_sum / np.maximum(cnt, 1)
    if drop:
        final_w = alive.astype(float)
    auc = float(roc_auc_score(noisy, -alm)) if noisy.any() and (~noisy).any() else None
    k = max(1, int(0.05 * N))
    prec = float(noisy[np.argsort(alm)[:k]].mean()) if noisy.any() else None
    yield "done", {"config": asdict(cfg), "history": history, "best": best, "weights": final_w,
                   "alm": alm, "noisy": noisy, "alm_auc": auc, "precision_at_5pct": prec,
                   "confusion_matrix": confusion_matrix(yte, predictions, labels=labels),
                   "resolved_lr": lr, "resolved_device": str(dev),
                   "seconds": time.time() - t0}


def run_lane(cfg, data, y_noisy):
    res = None
    for kind, payload in train_lane(cfg, data, y_noisy):
        if kind == "done":
            res = payload
    return res
