"""
Noise injection methods matching the LANE paper exactly.
Supports all noise types from the paper.
"""
import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Literal
from dataclasses import dataclass
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
import logging

logger = logging.getLogger(__name__)


@dataclass
class NoiseConfig:
    """Configuration for noise injection."""
    noise_type: Literal["symmetric", "paper_shuffle", "ordinal", "centroid", "asymmetric", "emotion_wheel"] = "paper_shuffle"
    rate: float = 0.2
    gamma: float = 1.0
    tau: float = 0.05
    seed: int = 42


# Paper's noise types
NOISE_TYPES = {
    "symmetric": "Flip to uniformly random OTHER class",
    "paper_shuffle": "Paper's setup: take rate% of samples and shuffle their labels among themselves",
    "ordinal": "Flip to nearby classes on ordered scale (e.g. star ratings): p ~ exp(-gamma*|y-k|)",
    "centroid": "Favor classes with similar training-text TF-IDF centroids",
    "asymmetric": "Flip to one fixed related class per label (ordinal neighbor or nearest centroid)",
    "emotion_wheel": "GoEmotions flips biased by distance on Plutchik's wheel",
}

# Plutchik's emotion wheel mapping for GoEmotions
PLUTCHIK_WHEEL = {
    "joy": ["amusement", "excitement", "joy", "optimism", "pride", "relief"],
    "trust": ["admiration", "approval", "caring", "gratitude", "love"],
    "fear": ["embarrassment", "fear", "nervousness"],
    "surprise": ["confusion", "realization", "surprise"],
    "sadness": ["disappointment", "grief", "sadness"],
    "disgust": ["disapproval", "disgust", "remorse"],
    "anger": ["anger", "annoyance"],
    "anticipation": ["curiosity", "desire"],
}

GOEMOTIONS_CLASSES = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring",
    "confusion", "curiosity", "desire", "disappointment", "disapproval",
    "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief",
    "joy", "love", "nervousness", "optimism", "pride", "realization",
    "relief", "remorse", "sadness", "surprise", "neutral"
]


def build_emotion_wheel_distances(class_names: List[str]) -> np.ndarray:
    """Build distance matrix based on Plutchik's wheel."""
    # Map each class to its root emotion
    class_to_root = {}
    for root, emotions in PLUTCHIK_WHEEL.items():
        for emo in emotions:
            class_to_root[emo] = root
    class_to_root["neutral"] = "neutral"
    
    n = len(class_names)
    distances = np.zeros((n, n))
    roots_list = list(PLUTCHIK_WHEEL.keys()) + ["neutral"]
    root_to_idx = {r: i for i, r in enumerate(roots_list)}
    
    for i, c1 in enumerate(class_names):
        for j, c2 in enumerate(class_names):
            if c1 == c2:
                distances[i, j] = 0
            else:
                r1 = class_to_root.get(c1, "neutral")
                r2 = class_to_root.get(c2, "neutral")
                if r1 == "neutral" or r2 == "neutral":
                    distances[i, j] = 2
                else:
                    idx1, idx2 = root_to_idx[r1], root_to_idx[r2]
                    diff = abs(idx1 - idx2)
                    distances[i, j] = min(diff, len(roots_list) - 1 - diff)
                    
    return distances


def compute_class_centroids(texts: List[str], labels: np.ndarray, 
                            n_classes: int, max_features: int = 30000) -> np.ndarray:
    """Compute TF-IDF centroids for each class."""
    try:
        vectorizer = TfidfVectorizer(min_df=2, sublinear_tf=True, max_features=max_features)
        X = vectorizer.fit_transform(texts)
    except ValueError:
        vectorizer = TfidfVectorizer(analyzer="char", max_features=max_features)
        X = vectorizer.fit_transform(texts)
        
    centroids = np.zeros((n_classes, X.shape[1]))
    for c in range(n_classes):
        mask = labels == c
        if mask.any():
            centroids[c] = np.asarray(X[mask].mean(axis=0)).ravel()
            
    centroids = normalize(centroids)
    similarity = centroids @ centroids.T
    return similarity


def make_noisy_labels(
    texts: List[str],
    labels: np.ndarray,
    n_classes: int,
    noise_type: str,
    rate: float,
    seed: int = 42,
    gamma: float = 1.0,
    tau: float = 0.05,
    class_names: Optional[List[str]] = None,
    mode: str = "ordinal",  # "ordinal" or "emotion"
    similarity: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float]:
    """
    Apply label noise to training labels only.
    Returns (noisy_labels, realized_noise_rate).
    """
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels).astype(int)
    n_samples = len(labels)
    
    if rate == 0:
        return labels.copy(), 0.0
        
    n_noisy = int(round(rate * n_samples))
    noisy_indices = rng.choice(n_samples, n_noisy, replace=False)
    noisy_labels = labels.copy()
    
    if noise_type == "paper_shuffle":
        # Paper's shuffle: permute labels among selected samples
        noisy_labels[noisy_indices] = rng.permutation(labels[noisy_indices])
        
    elif noise_type == "symmetric":
        # Uniform flip to any OTHER class
        for idx in noisy_indices:
            true_label = labels[idx]
            other_classes = [c for c in range(n_classes) if c != true_label]
            noisy_labels[idx] = rng.choice(other_classes)
            
    elif noise_type == "asymmetric":
        # Flip to one fixed related class per label
        if similarity is None and mode != "ordinal":
            similarity = compute_class_centroids(texts, labels, n_classes)
            
        for idx in noisy_indices:
            true_label = labels[idx]
            other_classes = [c for c in range(n_classes) if c != true_label]
            
            if mode == "ordinal":
                # Nearest ordinal neighbor
                distances = np.abs(np.array(other_classes) - true_label)
                related = other_classes[np.argmin(distances)]
            else:
                # Nearest centroid
                sim_scores = similarity[true_label, other_classes]
                related = other_classes[np.argmax(sim_scores)]
                
            noisy_labels[idx] = related
            
    elif noise_type in ("ordinal", "emotion_wheel"):
        # Semantic noise based on distance
        if noise_type == "emotion_wheel":
            if class_names is None:
                class_names = GOEMOTIONS_CLASSES
            distances = build_emotion_wheel_distances(class_names)
        else:
            # Ordinal distance
            distances = np.abs(np.arange(n_classes)[:, None] - np.arange(n_classes))
            
        for idx in noisy_indices:
            true_label = labels[idx]
            other_classes = [c for c in range(n_classes) if c != true_label]
            dist = distances[true_label, other_classes]
            
            # Probability proportional to exp(-gamma * distance)
            probs = np.exp(-gamma * (dist - dist.min()))
            probs = probs / probs.sum()
            noisy_labels[idx] = rng.choice(other_classes, p=probs)
            
    elif noise_type == "centroid":
        # Flip based on centroid similarity
        if similarity is None:
            similarity = compute_class_centroids(texts, labels, n_classes)
            
        for idx in noisy_indices:
            true_label = labels[idx]
            other_classes = [c for c in range(n_classes) if c != true_label]
            sim = similarity[true_label, other_classes]
            
            # Softmax with temperature
            probs = np.exp((sim - sim.max()) / tau)
            probs = probs / probs.sum()
            noisy_labels[idx] = rng.choice(other_classes, p=probs)
            
    else:
        raise ValueError(f"Unknown noise type: {noise_type}")
        
    realized_rate = float((noisy_labels != labels).mean())
    return noisy_labels, realized_rate


def get_flip_matrix(
    n_classes: int,
    noise_type: str,
    similarity: Optional[np.ndarray] = None,
    gamma: float = 1.0,
    tau: float = 0.05,
    class_names: Optional[List[str]] = None,
    mode: str = "ordinal",
) -> np.ndarray:
    """Get the theoretical flip probability matrix P(y'|y)."""
    P = np.zeros((n_classes, n_classes))
    
    if noise_type == "paper_shuffle":
        # Uniform over all classes (since shuffle preserves marginal)
        return np.ones((n_classes, n_classes)) / n_classes
        
    if noise_type == "centroid" and similarity is None:
        raise ValueError("Centroid noise requires similarity matrix")
        
    if noise_type == "emotion_wheel" and class_names is None:
        class_names = GOEMOTIONS_CLASSES
        
    for c in range(n_classes):
        other = [k for k in range(n_classes) if k != c]
        
        if noise_type == "symmetric":
            P[c, other] = 1.0 / len(other)
            
        elif noise_type == "asymmetric":
            if mode == "ordinal":
                related = min(other, key=lambda k: abs(k - c))
            else:
                related = max(other, key=lambda k: similarity[c, k])
            P[c, related] = 1.0
            
        elif noise_type in ("ordinal", "emotion_wheel"):
            if noise_type == "emotion_wheel":
                distances = build_emotion_wheel_distances(class_names)
                dist = distances[c, other]
            else:
                dist = np.abs(np.array(other) - c)
                
            values = np.exp(-gamma * (dist - dist.min()))
            P[c, other] = values / values.sum()
            
        elif noise_type == "centroid":
            sim = similarity[c, other]
            values = np.exp((sim - sim.max()) / tau)
            P[c, other] = values / values.sum()
            
    return P


def analyze_noise_transition(
    clean_labels: np.ndarray,
    noisy_labels: np.ndarray,
    class_names: List[str],
) -> Dict[str, Any]:
    """Analyze the noise transition matrix."""
    n_classes = len(class_names)
    transition = np.zeros((n_classes, n_classes), dtype=int)
    
    for c, n in zip(clean_labels, noisy_labels):
        transition[c, n] += 1
        
    # Normalize to probabilities
    row_sums = transition.sum(axis=1, keepdims=True)
    probs = np.divide(transition, row_sums, out=np.zeros_like(transition, dtype=float), where=row_sums > 0)
    
    # Per-class noise rates
    noise_per_class = 1 - np.diag(probs)
    
    return {
        "transition_counts": transition,
        "transition_probs": probs,
        "noise_per_class": noise_per_class,
        "overall_noise_rate": float((clean_labels != noisy_labels).mean()),
        "class_names": class_names,
    }


# Paper's exact noise settings from Table 10
PAPER_NOISE_SETTINGS = {
    "sst5": {
        "ordinal": {"noise_type": "ordinal", "rate": 0.2, "gamma": 1.0},
    },
    "goemotions": {
        "centroid": {"noise_type": "centroid", "rate": 0.2, "tau": 0.05},
        "emotion_wheel": {"noise_type": "emotion_wheel", "rate": 0.2, "gamma": 1.0},
    },
}


def apply_paper_noise(
    dataset_name: str,
    texts: List[str],
    labels: np.ndarray,
    n_classes: int,
    noise_setting: str,
    seed: int = 42,
    class_names: Optional[List[str]] = None,
) -> Tuple[np.ndarray, float]:
    """Apply paper's exact noise settings."""
    settings = PAPER_NOISE_SETTINGS.get(dataset_name.lower(), {}).get(noise_setting)
    if not settings:
        raise ValueError(f"Unknown paper noise setting: {dataset_name}/{noise_setting}")
        
    similarity = None
    if settings["noise_type"] in ("centroid", "asymmetric"):
        similarity = compute_class_centroids(texts, labels, n_classes)
        
    return make_noisy_labels(
        texts=texts,
        labels=labels,
        n_classes=n_classes,
        noise_type=settings["noise_type"],
        rate=settings["rate"],
        seed=seed,
        gamma=settings.get("gamma", 1.0),
        tau=settings.get("tau", 0.05),
        class_names=class_names,
        similarity=similarity,
    )