"""Label-noise injection (applied to TRAIN labels only)."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .data import GOEMO_NAMES

KINDS = ["symmetric", "paper_shuffle", "ordinal", "centroid", "asymmetric", "emotion_wheel"]
KIND_HELP = {
    "symmetric": "flip to a uniformly random OTHER class",
    "paper_shuffle": "paper's setup: take rate% of samples and shuffle their labels among themselves",
    "ordinal": "flip to nearby classes on an ordered scale (e.g. star ratings): p ~ exp(-gamma*|y-k|)",
    "centroid": "favor classes with similar training-text TF-IDF centroids",
    "asymmetric": "flip to one fixed related class per label (ordinal neighbor or nearest centroid)",
    "emotion_wheel": "GoEmotions flips biased by distance on Plutchik's wheel",
}
WHEEL_ROOTS = {
    "joy": ("amusement", "excitement", "joy", "optimism", "pride", "relief"),
    "trust": ("admiration", "approval", "caring", "gratitude", "love"),
    "fear": ("embarrassment", "fear", "nervousness"),
    "surprise": ("confusion", "realization", "surprise"),
    "sadness": ("disappointment", "grief", "sadness"),
    "disgust": ("disapproval", "disgust", "remorse"),
    "anger": ("anger", "annoyance"),
    "anticipation": ("curiosity", "desire"),
}
WHEEL_INDEX = {label: index for index, labels in enumerate(WHEEL_ROOTS.values()) for label in labels}


def emotion_distances():
    """Local secondary-emotion mapping and neutral rule for the paper's noise model."""
    roots = np.array([WHEEL_INDEX.get(label, -1) for label in GOEMO_NAMES])
    steps = np.abs(roots[:, None] - roots)
    distance = np.minimum(steps, len(WHEEL_ROOTS) - steps)
    distance[(roots[:, None] == -1) | (roots == -1)] = 2
    np.fill_diagonal(distance, 0)
    return distance


def class_similarity(texts, y, n_classes):
    """Cosine similarity between TF-IDF class centroids (K x K)."""
    try:
        X = TfidfVectorizer(min_df=2, sublinear_tf=True, max_features=30000).fit_transform(texts)
    except ValueError:
        X = TfidfVectorizer(analyzer="char", max_features=30000).fit_transform(texts)
    y = np.asarray(y)
    cent = np.zeros((n_classes, X.shape[1]))
    for c in range(n_classes):
        m = y == c
        if m.any():
            cent[c] = np.asarray(X[m].mean(axis=0)).ravel()
    cent = normalize(cent)
    return cent @ cent.T


def validate_noise(kind, rate, gamma, tau, mode):
    if kind not in KINDS or not np.isfinite(rate) or not 0 <= rate <= 1:
        raise ValueError("Choose a supported noise type and a rate from 0 to 1.")
    if kind == "ordinal" and mode != "ordinal":
        raise ValueError("Ordinal noise requires an ordered dataset, such as SST-5.")
    if kind == "emotion_wheel" and mode != "emotion":
        raise ValueError("Emotion-wheel noise requires the GoEmotions dataset.")
    if kind in ("ordinal", "emotion_wheel") and (not np.isfinite(gamma) or gamma < 0):
        raise ValueError("Semantic distance strength must be finite and nonnegative.")
    if kind == "centroid" and (not np.isfinite(tau) or tau < 1e-8):
        raise ValueError("Centroid temperature must be at least 0.00000001.")


def flip_matrix(kind, n_classes, sim=None, gamma=1.0, tau=0.05, labels=None, mode="ordinal"):
    validate_noise(kind, 0, gamma, tau, mode)
    active = np.unique(labels) if labels is not None else np.arange(n_classes)
    P = np.zeros((n_classes, n_classes))
    if kind == "paper_shuffle":
        if labels is None or len(labels) == 0:
            raise ValueError("Shuffle probabilities require the training labels.")
        return np.broadcast_to(np.bincount(labels, minlength=n_classes) / len(labels), P.shape).copy()
    if len(active) < 2:
        raise ValueError("Noise injection needs at least two training classes.")
    wheel = emotion_distances() if kind == "emotion_wheel" else None
    if wheel is not None and n_classes != len(wheel):
        raise ValueError("Emotion-wheel noise requires all GoEmotions class IDs.")
    for c in active:
        other = active[active != c]
        distance = np.abs(other - c)
        if kind == "asymmetric":
            related = np.argmin(distance) if mode == "ordinal" else np.argmax(sim[c, other])
            P[c, other[related]] = 1
        elif kind in ("ordinal", "emotion_wheel"):
            if wheel is not None:
                distance = wheel[c, other]
            values = np.exp(-gamma * (distance - distance.min()))
            P[c, other] = values / values.sum()
        elif kind == "centroid":
            similarity = sim[c, other]
            values = np.exp((similarity - similarity.max()) / tau)
            P[c, other] = values / values.sum()
        else:
            P[c, other] = 1 / len(other)
    return P


def needs_similarity(kind, mode):
    return kind == "centroid" or (kind == "asymmetric" and mode != "ordinal")


def make_noisy(texts, y, n_classes, kind, rate, seed=0, gamma=1.0, tau=0.05, sim=None, mode="ordinal"):
    """Return (noisy_labels, realised_noise_rate)."""
    validate_noise(kind, rate, gamma, tau, mode)
    if not 0 <= seed < 2**32:
        raise ValueError("Use a seed between 0 and 4294967295.")
    y = np.asarray(y).astype(int)
    if y.ndim != 1 or len(y) != len(texts) or not len(y) or (y < 0).any() or (y >= n_classes).any():
        raise ValueError("Expected one valid class ID per training text.")
    noisy = y.copy()
    rng = np.random.default_rng(seed)
    n = int(round(rate * len(y)))
    if n == 0:
        return noisy, 0.0
    idx = rng.choice(len(y), n, replace=False)
    if kind == "paper_shuffle":
        noisy[idx] = rng.permutation(y[idx])
    else:
        if needs_similarity(kind, mode) and sim is None:
            sim = class_similarity(texts, y, n_classes)
        P = flip_matrix(kind, n_classes, sim, gamma, tau, labels=y, mode=mode)
        for c in np.unique(y[idx]):
            sel = idx[y[idx] == c]
            noisy[sel] = rng.choice(n_classes, size=len(sel), p=P[c])
    return noisy, float((noisy != y).mean())
