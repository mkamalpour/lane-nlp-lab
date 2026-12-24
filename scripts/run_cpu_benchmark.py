"""Matched text classifiers with shared training samples and label corruption."""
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

from nlp_lab.data.datasets import load_dataset_splits
from nlp_lab.data.noise import make_noisy_labels
from nlp_lab.models.lane import LANEConfig, run_lane_experiment
from nlp_lab.models.neural import NeuralModelConfig, create_model
from nlp_lab.training.trainer import compute_classification_metrics, set_seed
from nlp_lab.utils.paths import RESULTS_DIR

METRICS = ("accuracy", "macro_f1", "weighted_f1")
VARIANTS = ("ce", "lane", "lane_sim", "lane_alm")


def run_neural(name, train, noisy, validation, val_y, test, test_y, classes, vocab_size, seed, epochs, device,
               embed_dim=32, hidden_dim=32):
    set_seed(seed)
    model = create_model(name, NeuralModelConfig(
        name=name, num_classes=classes, vocab_size=vocab_size, max_length=train.shape[1],
        embed_dim=embed_dim, hidden_dim=hidden_dim,
    )).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    loader = DataLoader(
        TensorDataset(train, torch.as_tensor(noisy, dtype=torch.long)), batch_size=64,
        shuffle=True, generator=torch.Generator().manual_seed(seed),
    )

    def predict(tokens):
        model.eval()
        with torch.no_grad():
            return torch.cat([
                model(x, x.ne(0)).argmax(1).cpu()
                for x in (batch.to(device) for batch in tokens.split(128))
            ]).numpy()

    best_f1 = -1
    for _ in range(epochs):
        model.train()
        for tokens, labels in loader:
            tokens, labels = tokens.to(device), labels.to(device)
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


def compare(dataset, train_size, epochs, save, neural_models, device, suite, seeds, noise_rates,
            embed_dim=32, hidden_dim=32, max_length=48):
    splits = load_dataset_splits(dataset)
    full_train = splits["train"]
    train = full_train
    if 0 < train_size < len(full_train):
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
    if suite != "neural":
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
        ids = np.zeros((len(texts), max_length), dtype=np.int64)
        for i, text in enumerate(texts):
            tokens = analyze(text)[:max_length]
            ids[i, :len(tokens)] = [vocab.get(token, -1) + 2 for token in tokens]
        return torch.from_numpy(ids)

    encoded = {id(texts): encode(texts) for texts in (train_x, val_x, test_x)}

    def tokenizer(texts, **kwargs):
        ids = encoded[id(texts)]
        return {"input_ids": ids, "attention_mask": ids.ne(0)}

    token_seconds = perf_counter() - start
    for rate in noise_rates:
        for seed in seeds:
            noisy, realized = make_noisy_labels(train_x, train_y, len(names), "paper_shuffle", rate, seed)

            def record(method, start, metrics, feature_seconds, auc=None, precision=None, run_device=device):
                save({
                    "dataset": dataset, "method": method, "seed": seed, "device": run_device,
                    "requested_noise": rate, "realized_noise": realized,
                    "train_rows": len(train_y), "validation_rows": len(val_y), "test_rows": len(test_y),
                    **{key: metrics[key] for key in METRICS},
                    "seconds": perf_counter() - start, "shared_feature_seconds": feature_seconds,
                    "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20 if run_device == "cuda" else None,
                    "noise_auc": auc, "precision_at_5pct": precision,
                })

            if suite != "neural":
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
                    record(name, start, metrics, tfidf_seconds, run_device="cpu")

            if suite == "classical":
                continue
            for name in neural_models:
                if device == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                start = perf_counter()
                metrics = run_neural(
                    name, encoded[id(train_x)], noisy, encoded[id(val_x)], val_y,
                    encoded[id(test_x)], test_y, len(names), len(vocab) + 2, seed, epochs, device,
                    embed_dim, hidden_dim,
                )
                record(name.upper(), start, metrics, token_seconds)
            if suite == "neural":
                continue
            for variant in VARIANTS:
                if device == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                start = perf_counter()
                result = run_lane_experiment(
                    LANEConfig(
                        variant=variant, backbone="bow", vocab_size=len(vocab) + 2,
                        num_classes=len(names), embed_dim=32, epochs=epochs, batch_size=64,
                        max_length=48, seed=seed, device=device, stat_scope="historical",
                        num_workers=0,
                    ),
                    train_x, train_y, val_x, val_y, test_x, test_y, noisy, tokenizer, list(map(str, names)),
                )
                record(variant, start, result["test_metrics"], token_seconds,
                       result["alm_auc"], result["precision_at_5pct"])
        print(f"{dataset}: {rate:.0%} shuffle complete", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-size", type=int, default=4096, help="Use 0 for full training splits.")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--datasets", nargs="+", default=["sst5", "goemotions"],
                        help="Built-in names or your own .csv/.jsonl/.parquet files.")
    parser.add_argument("--embed-dim", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=48)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    suites = parser.add_mutually_exclusive_group()
    suites.add_argument("--classical-only", dest="suite", action="store_const", const="classical")
    suites.add_argument("--neural-only", dest="suite", action="store_const", const="neural")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--noise-rates", nargs="+", type=float, default=[0., .2, .4])
    parser.add_argument("--neural-models", nargs="+", choices=("cnn", "rnn", "lstm"), default=["cnn"])
    parser.add_argument("--output", type=Path, default=RESULTS_DIR / "cpu-benchmark" / "matched.csv")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment.")
    if any(not 0 <= rate <= 1 for rate in args.noise_rates):
        parser.error("Noise rates must be between 0 and 1.")
    if (args.train_size != 0 and args.train_size < 128) or args.epochs < 1:
        parser.error("Use the full split or at least 128 training rows, and at least one epoch.")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="") as stream, threadpool_limits(limits=2):
        fields = (
            "dataset", "method", "seed", "device", "requested_noise", "realized_noise", "train_rows",
            "validation_rows", "test_rows", *METRICS, "seconds", "shared_feature_seconds", "peak_allocated_mib",
            "noise_auc", "precision_at_5pct",
        )
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()

        def save(row):
            writer.writerow(row)
            stream.flush()

        for dataset in args.datasets:
            compare(
                dataset, args.train_size, args.epochs, save, args.neural_models,
                args.device, args.suite, args.seeds, args.noise_rates,
                args.embed_dim, args.hidden_dim, args.max_length,
            )


if __name__ == "__main__":
    main()
