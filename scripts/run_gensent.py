"""Reproduce the GenSent classifier pool and validation-selected ensemble."""

import argparse
import hashlib
import json
import re
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import TreebankWordTokenizer
from scipy.sparse import hstack
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits


def preprocess(texts):
    keep = {"against", "love", "no", "nor", "not", "never"}
    excluded = set(stopwords.words("english")) - keep
    tokenize = TreebankWordTokenizer().tokenize
    stem = lru_cache(maxsize=100_000)(PorterStemmer().stem)
    for text in texts:
        text = re.sub(r"https?://\S+|www\.\S+", " urltoken ", text.lower())
        text = re.sub(r"(?<!\w)@\w+", " usertoken ", text)
        text = re.sub(r"n['’]t\b", " not", text)
        text = re.sub(r"([a-z])\1{2,}", r"\1\1", text)
        text = " ".join(re.findall(r"[^\W\d_]+", text))
        yield " ".join(stem(token) for token in tokenize(text) if token not in excluded)


def classifier_pool(seed):
    all_features = "btg"
    svm = [
        ("linear", 3, "auto", "btg"), ("linear", 3, "auto", "bg"),
        ("linear", 8, "auto", "tg"), ("linear", 8, "scale", "btg"),
        ("linear", 8, "scale", "bt"), ("rbf", 3, "auto", "btg"),
        ("rbf", 8, "auto", "bg"), ("rbf", 3, "scale", "tg"),
        ("rbf", 3, "scale", "bt"),
    ]
    for number, (kernel, degree, gamma, features) in enumerate(svm, 1):
        yield f"SVM{number}", features, SVC(kernel=kernel, degree=degree, gamma=gamma, cache_size=512)
    for number, features in enumerate((all_features, "bt"), 1):
        yield f"NB{number}", features, MultinomialNB()
    for number, (state, features) in enumerate(((0, "btg"), (1, "bg"), (2, "bt"), (2, "btg")), 1):
        yield f"LR{number}", features, LogisticRegression(random_state=state, max_iter=1000)
    for number, (trees, depth, state, features) in enumerate(
        ((100, 3, 0, "btg"), (100, 5, 1, "bg"), (200, 3, 0, "btg"), (200, 5, 1, "bg")), 1
    ):
        yield f"RF{number}", features, RandomForestClassifier(
            n_estimators=trees, max_depth=depth, random_state=state, n_jobs=2,
        )
    for number, (loss, epochs, features) in enumerate(
        (("log_loss", 3, "btg"), ("log_loss", 5, "bg"), ("hinge", 5, "tg"), ("hinge", 8, "bt")), 1
    ):
        yield f"SGD{number}", features, SGDClassifier(
            loss=loss, max_iter=epochs, tol=None, random_state=seed,
        )
    for number, depth in enumerate((3, 5), 1):
        yield f"DT{number}", all_features, DecisionTreeClassifier(
            criterion="entropy", max_depth=depth, random_state=seed,
        )


def vote_tensor(predictions, weights, classes):
    return (np.eye(classes, dtype=np.float32)[predictions] * weights[:, None, None]).astype(np.float32)


def optimize(votes, labels, rng, population_size, generations, selection):
    model_count, sample_count, class_count = votes.shape
    flattened = votes.reshape(model_count, -1)
    population = rng.random((population_size, model_count)) < 0.5
    elite_count = max(1, population_size // 10)
    history = []
    cache = {}
    for generation in range(generations + 1):
        population[~population.any(axis=1), 0] = True
        keys = [tuple(row) for row in population]
        missing = list(dict.fromkeys(key for key in keys if key not in cache))
        if missing:
            scores = np.asarray(missing, dtype=np.float32) @ flattened
            predictions = scores.reshape(-1, sample_count, class_count).argmax(axis=2)
            cache.update(zip(missing, (predictions == labels).mean(axis=1)))
        fitness = np.array([cache[key] for key in keys])
        order = np.lexsort((population.sum(axis=1), -fitness))
        history.append(float(fitness[order[0]]))
        if generation == generations:
            return population[order[0]], history, len(cache)

        children = population_size - elite_count
        if selection == "tournament":
            candidates = rng.integers(population_size, size=(children, 2, 3))
            winners = fitness[candidates].argmax(axis=2, keepdims=True)
            parents = np.take_along_axis(candidates, winners, axis=2).squeeze(axis=2)
        else:
            total = fitness.sum()
            probabilities = fitness / total if total else None
            parents = rng.choice(population_size, size=(children, 2), p=probabilities)
        crossover_at = rng.integers(1, model_count, size=(children, 1))
        copy_second = (np.arange(model_count) >= crossover_at) & (rng.random((children, 1)) < 0.5)
        offspring = np.where(copy_second, population[parents[:, 1]], population[parents[:, 0]])
        mutations = rng.random(offspring.shape) < 0.1
        offspring[mutations] = rng.random(mutations.sum()) < 0.5
        population = np.vstack((population[order[:elite_count]], offspring))


def metrics(actual, predicted, class_count):
    labels = np.arange(class_count)
    precision, recall, f1, support = precision_recall_fscore_support(
        actual, predicted, labels=labels, zero_division=0,
    )
    errors = abs(actual - predicted)
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "weighted_f1": float(np.average(f1, weights=support)),
        "positive_negative_f1": float(f1[[0, -1]].mean()),
        "ordinal_macro_mae": float(np.mean([errors[actual == value].mean() for value in labels])),
        "ordinal_micro_mae": float(errors.mean()),
        "confusion_matrix": confusion_matrix(actual, predicted, labels=labels).tolist(),
    }


def run(frame, args):
    started = time.perf_counter()
    frame = frame.dropna(subset=["text", "label"]).copy()
    frame = frame[frame.text.str.strip().ne("")].reset_index(drop=True)
    frame["label"], labels = pd.factorize(frame.label, sort=True)
    train_fraction, validation_fraction = (0.50, 0.20) if args.split == "text" else (0.56, 0.14)
    train, remainder = train_test_split(
        frame, train_size=train_fraction, stratify=frame.label, random_state=args.seed,
    )
    validation, test = train_test_split(
        remainder, train_size=validation_fraction / (1 - train_fraction),
        stratify=remainder.label, random_state=args.seed,
    )
    if args.train_cap and len(train) > args.train_cap:
        train, _ = train_test_split(
            train, train_size=args.train_cap, stratify=train.label, random_state=args.seed,
        )
    parts = [train, validation, test]
    split_overlap = {}
    for column in ("text", "tweet_id"):
        if column in frame:
            fit_values = set(train[column]) | set(validation[column])
            split_overlap[column] = int(test[column].isin(fit_values).sum())
    processed = [list(preprocess(part.text)) for part in parts]
    vectorizers = {
        "b": CountVectorizer(binary=True), "t": TfidfVectorizer(),
        "g": CountVectorizer(ngram_range=(2, 2)),
    }
    blocks = {}
    for key, vectorizer in vectorizers.items():
        blocks[key] = [vectorizer.fit_transform(processed[0]),
                       *(vectorizer.transform(text) for text in processed[1:])]

    y_train, y_val, y_test = (part.label.to_numpy() for part in parts)
    rng = np.random.default_rng(args.seed)
    indices = [np.flatnonzero(y_train == label) for label in range(len(labels))]
    largest = max(map(len, indices))
    balanced = np.concatenate([
        np.concatenate((rows, rng.choice(rows, largest - len(rows), replace=True))) for rows in indices
    ])
    balanced = rng.permutation(balanced)
    matrices = {}
    names, weights, validation_predictions, test_predictions = [], [], [], []
    validation_accuracy = []
    for name, features, classifier in classifier_pool(args.seed):
        if features not in matrices:
            matrices[features] = [hstack([blocks[key][index] for key in features], format="csr")
                                  for index in range(len(parts))]
        x_train, x_val, x_test = matrices[features]
        classifier.fit(x_train[balanced], y_train[balanced])
        predicted_val = classifier.predict(x_val)
        validation_predictions.append(predicted_val)
        test_predictions.append(classifier.predict(x_test))
        accuracy = accuracy_score(y_val, predicted_val)
        validation_accuracy.append(accuracy)
        weights.append(accuracy if args.weights == "validation"
                       else accuracy_score(y_train, classifier.predict(x_train)))
        names.append(name)

    val_votes = vote_tensor(np.asarray(validation_predictions), np.asarray(weights), len(labels))
    test_votes = vote_tensor(np.asarray(test_predictions), np.asarray(weights), len(labels))
    optimized, history, evaluations = optimize(
        val_votes, y_val, rng, args.population, args.generations, args.selection,
    )
    best = int(np.argmax(validation_accuracy))
    choices = {"best_base": np.arange(len(names)) == best,
               "full_ensemble": np.ones(len(names), dtype=bool), "gensent": optimized}
    return {
        "dataset": args.dataset, "seed": args.seed, "population": args.population,
        "generations": args.generations, "selection": args.selection, "weights": args.weights,
        "split": args.split,
        "train_cap": args.train_cap, "label_order": labels.tolist(),
        "sizes": dict(zip(("train", "validation", "test"), map(len, parts))),
        "class_counts": {name: part.label.value_counts().sort_index().tolist()
                         for name, part in zip(("train", "validation", "test"), parts)},
        "test_rows_seen_in_train_or_validation": split_overlap,
        "oversampled_train_size": len(balanced), "fitness_history": history,
        "unique_ensembles_evaluated": evaluations,
        "base_validation_accuracy": dict(zip(names, validation_accuracy)),
        "results": {
            key: {"members": list(np.array(names)[mask]),
                  "validation_accuracy": float((val_votes[mask].sum(axis=0).argmax(axis=1) == y_val).mean()),
                  **metrics(y_test, test_votes[mask].sum(axis=0).argmax(axis=1), len(labels))}
            for key, mask in choices.items()
        },
        "seconds": time.perf_counter() - started,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="Name used in the results")
    parser.add_argument("--input", type=Path, nargs="+", required=True,
                        help="Labeled CSV or Parquet files with text and ordered label columns")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--population", type=int, default=100)
    parser.add_argument("--generations", type=int, default=1000)
    parser.add_argument("--train-cap", type=int)
    parser.add_argument("--split", choices=("text", "table"), default="text",
                        help="50/20/30 (section 4.3) or 56/14/30 (Table 2)")
    parser.add_argument("--selection", choices=("tournament", "fitness-proportional"), default="tournament")
    parser.add_argument("--weights", choices=("validation", "training"), default="validation")
    args = parser.parse_args()
    if args.population < 2 or args.generations < 1:
        parser.error("Use a population of at least two and at least one generation.")
    frames = [pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
              for path in args.input]
    with threadpool_limits(limits=2):
        result = run(pd.concat(frames, ignore_index=True), args)
    result["inputs"] = []
    for path in args.input:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        result["inputs"].append({"name": path.name, "sha256": digest.hexdigest()})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(args.output)
    print(json.dumps({key: value["accuracy"] for key, value in result["results"].items()}), flush=True)


if __name__ == "__main__":
    main()
