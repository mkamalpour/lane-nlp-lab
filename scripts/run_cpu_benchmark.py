"""Matched CPU comparison with shared training samples and label corruption."""
import argparse
import csv
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lane_lab.data.datasets import load_dataset_splits
from lane_lab.data.noise import make_noisy_labels
from lane_lab.models.lane import LANEConfig, run_lane_experiment
from lane_lab.models.neural import NeuralModelConfig, create_model
from lane_lab.training.trainer import compute_classification_metrics, set_seed
from lane_lab.utils.paths import RESULTS_DIR

METRICS = ("accuracy", "macro_f1", "weighted_f1")
VARIANTS = ("ce", "lane", "lane_sim", "lane_alm")


def run_cnn(train, noisy, validation, val_y, test, test_y, classes, vocab_size, seed, epochs):
    set_seed(seed)
    model = create_model("cnn", NeuralModelConfig(
        name="cnn", num_classes=classes, vocab_size=vocab_size, max_length=train.shape[1],
        embed_dim=32, hidden_dim=32,
    ))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    loader = DataLoader(
        TensorDataset(train, torch.as_tensor(noisy, dtype=torch.long)), batch_size=64,
        shuffle=True, generator=torch.Generator().manual_seed(seed),
    )

    def predict(tokens):
        model.eval()
        with torch.no_grad():
            return torch.cat([model(x, x.ne(0)).argmax(1) for x in tokens.split(128)]).numpy()

    best_f1 = -1
    for _ in range(epochs):
        model.train()
        for tokens, labels in loader:
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(tokens, tokens.ne(0)), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
        score = compute_classification_metrics(val_y, predict(validation), list(range(classes)))["macro_f1"]
        if score > best_f1:
            best_f1 = score
            best = {key: value.detach().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best)
    return compute_classification_metrics(test_y, predict(test), list(range(classes)))


def compare(dataset, train_size, epochs, save):
    splits = load_dataset_splits(dataset)
    full_train = splits["train"]
    train, _ = train_test_split(
        full_train, train_size=train_size, random_state=0, stratify=full_train.label,
    )
    validation, test = splits["validation"], splits["test"]
    names = sorted(full_train.label.unique())
    mapping = {label: i for i, label in enumerate(names)}
    train_y, val_y, test_y = (
        frame.label.map(mapping).to_numpy(dtype=int) for frame in (train, validation, test)
    )
    train_x, val_x, test_x = (frame.text.tolist() for frame in (train, validation, test))
    start = perf_counter()
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=50000, sublinear_tf=True)
    sparse_train = vectorizer.fit_transform(train_x)
    sparse_test = vectorizer.transform(test_x)
    tfidf_seconds = perf_counter() - start

    start = perf_counter()
    words = CountVectorizer(max_features=8000, token_pattern=r"(?u)\b\w+\b").fit(train_x)
    analyze = words.build_analyzer()
    vocab = words.vocabulary_

    def encode(texts):
        ids = np.zeros((len(texts), 48), dtype=np.int64)
        for i, text in enumerate(texts):
            tokens = analyze(text)[:48]
            ids[i, :len(tokens)] = [vocab.get(token, -1) + 2 for token in tokens]
        return torch.from_numpy(ids)

    encoded = {id(texts): encode(texts) for texts in (train_x, val_x, test_x)}

    def tokenizer(texts, **kwargs):
        ids = encoded[id(texts)]
        return {"input_ids": ids, "attention_mask": ids.ne(0)}

    token_seconds = perf_counter() - start
    for rate in (0., .2, .4):
        for seed in range(3):
            noisy, realized = make_noisy_labels(train_x, train_y, len(names), "paper_shuffle", rate, seed)

            def record(method, start, metrics, feature_seconds, auc=None, precision=None):
                save({
                    "dataset": dataset, "method": method, "seed": seed,
                    "requested_noise": rate, "realized_noise": realized,
                    "train_rows": len(train_y), "validation_rows": len(val_y), "test_rows": len(test_y),
                    **{key: metrics[key] for key in METRICS},
                    "seconds": perf_counter() - start, "shared_feature_seconds": feature_seconds,
                    "noise_auc": auc, "precision_at_5pct": precision,
                })

            for name, model in (
                ("Logistic regression", LogisticRegression(max_iter=500, random_state=seed)),
                ("Naive Bayes", MultinomialNB()),
                ("Linear SVM", LinearSVC(random_state=seed)),
            ):
                start = perf_counter()
                model.fit(sparse_train, noisy)
                metrics = compute_classification_metrics(
                    test_y, model.predict(sparse_test), list(range(len(names)))
                )
                record(name, start, metrics, tfidf_seconds)

            start = perf_counter()
            metrics = run_cnn(
                encoded[id(train_x)], noisy, encoded[id(val_x)], val_y,
                encoded[id(test_x)], test_y, len(names), len(vocab) + 2, seed, epochs,
            )
            record("CNN", start, metrics, token_seconds)
            for variant in VARIANTS:
                start = perf_counter()
                result = run_lane_experiment(
                    LANEConfig(
                        variant=variant, backbone="bow", vocab_size=len(vocab) + 2,
                        num_classes=len(names), embed_dim=32, epochs=epochs, batch_size=64,
                        max_length=48, seed=seed, device="cpu", stat_scope="historical",
                    ),
                    train_x, train_y, val_x, val_y, test_x, test_y, noisy, tokenizer, list(map(str, names)),
                )
                record(variant, start, result["test_metrics"], token_seconds,
                       result["alm_auc"], result["precision_at_5pct"])
        print(f"{dataset}: {rate:.0%} shuffle complete", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-size", type=int, default=4096)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--output", type=Path, default=RESULTS_DIR / "cpu-benchmark" / "matched.csv")
    args = parser.parse_args()
    if args.train_size < 128 or args.epochs < 1:
        parser.error("Use at least 128 training rows and one epoch.")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="") as stream, threadpool_limits(limits=2):
        fields = (
            "dataset", "method", "seed", "requested_noise", "realized_noise", "train_rows",
            "validation_rows", "test_rows", *METRICS, "seconds", "shared_feature_seconds",
            "noise_auc", "precision_at_5pct",
        )
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()

        def save(row):
            writer.writerow(row)
            stream.flush()

        for dataset in ("sst5", "goemotions"):
            compare(dataset, args.train_size, args.epochs, save)


if __name__ == "__main__":
    main()
