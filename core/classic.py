"""Classic classifiers (TF-IDF features) under label noise."""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from .noise import class_similarity, make_noisy, needs_similarity

# name: (constructor(hyperparameter), grid searched on the CLEAN validation set)
MODELS = {
    "Naive Bayes": (lambda h: MultinomialNB(alpha=h), [0.1, 0.5, 1.0]),
    "Logistic Regression": (lambda h: LogisticRegression(C=h, max_iter=1000), [0.5, 1.0, 5.0]),
    "Linear SVM": (lambda h: LinearSVC(C=h), [0.1, 0.5, 1.0]),
    "kNN": (lambda h: KNeighborsClassifier(n_neighbors=h, metric="cosine", algorithm="brute"), [1, 5, 15, 31]),
    "Decision Tree": (lambda h: DecisionTreeClassifier(max_depth=h, random_state=0), [10, 30, None]),
    "Random Forest": (lambda h: RandomForestClassifier(n_estimators=h, n_jobs=-1, random_state=0), [100]),
}
DEFAULT_MODELS = ["Naive Bayes", "Logistic Regression", "Linear SVM"]


def run_classic(data, models, rates, seeds, kind="symmetric", gamma=1.0, tau=0.05,
                tune=True, sim=None):
    """Generator yielding (log_message, partial_dataframe)."""
    tr, va, te = data["train"], data["val"], data["test"]
    K = data["n_classes"]
    if not models or not rates or not seeds or any(name not in MODELS for name in models):
        raise ValueError("Choose classifiers, noise rates, and seeds before starting.")
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, token_pattern=r"(?u)\b\w+\b",
                          sublinear_tf=True, max_features=50000)
    try:
        Xtr = vec.fit_transform(tr.text)
    except ValueError:
        vec.set_params(analyzer="char")
        Xtr = vec.fit_transform(tr.text)
    Xva, Xte = vec.transform(va.text), vec.transform(te.text)
    ytr, yva, yte = tr.label.values, va.label.values, te.label.values
    labels = np.arange(K)
    rows, confusions = [], []
    if sim is None and any(rates) and needs_similarity(kind, data["mode"]):
        sim = class_similarity(tr.text.tolist(), ytr, K)
    for rate in rates:
        for seed in seeds:
            yn, real = make_noisy(tr.text.tolist(), ytr, K, kind, rate, seed, gamma, tau, sim, data["mode"])
            if len(np.unique(yn)) < 2:
                raise ValueError(f"Noise rate {rate:g}, seed {seed} left only one training class. Try a lower rate.")
            for name in models:
                make, grid = MODELS[name]
                if name == "kNN":
                    grid = [k for k in grid if k <= len(tr)]
                cand = grid if tune else [grid[len(grid) // 2]]
                best = None
                for h in cand:
                    clf = make(h).fit(Xtr, yn)
                    f1 = f1_score(yva, clf.predict(Xva), labels=labels, average="macro", zero_division=0)
                    if best is None or f1 > best[0]:
                        best = (f1, h, clf)
                val_f1, h, clf = best
                p = clf.predict(Xte)
                run = {"model": name, "rate": rate, "realised_rate": real, "seed": seed,
                       "noise": kind, "gamma": gamma, "tau": tau}
                rows.append({**run, "param": str(h), "tuned": tune, "val_macro_f1": val_f1,
                             "acc": accuracy_score(yte, p),
                             "macro_f1": f1_score(yte, p, labels=labels, average="macro", zero_division=0),
                             "weighted_f1": f1_score(yte, p, labels=labels, average="weighted", zero_division=0)})
                matrix = confusion_matrix(yte, p, labels=labels)
                confusions.extend({**run, "actual": actual, "predicted": predicted, "count": int(matrix[i, j])}
                                  for i, actual in enumerate(data["names"])
                                  for j, predicted in enumerate(data["names"]))
            yield f"noise={rate:.2f} seed={seed} (realised {real:.3f}) done", pd.DataFrame(rows)
    results = pd.DataFrame(rows)
    results.attrs["confusions"] = pd.DataFrame(confusions)
    yield "finished", results
