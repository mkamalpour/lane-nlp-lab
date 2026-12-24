"""LSTM with Attention experiment on LANE noisy-label task.

Builds on the previous LANE assignment: applies an LSTM+Attention classifier
to SST-5 and GoEmotions with seeded label noise (paper_shuffle), and compares
against plain LSTM (no attention) and cross-entropy baseline.

Usage:
    python scripts/run_lstm_attention.py --dataset sst5 --noise-rate 0.2 --seed 0 --epochs 10
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nlp_lab.data.datasets import load_dataset_splits
from nlp_lab.data.noise import make_noisy_labels
from nlp_lab.models.neural import (
    LSTMWithAttentionClassifier,
    RNNClassifier,
    NeuralModelConfig,
    create_model,
    get_model_config,
)
from nlp_lab.training.trainer import TrainingConfig, Trainer, set_seed, compute_classification_metrics
from nlp_lab.utils.paths import RESULTS_DIR, configure_cache


def build_loaders(train_texts, train_labels, val_texts, val_labels, test_texts, test_labels,
                  vocab_size, batch_size=32, max_length=256):
    """Build DataLoaders from text splits using a simple CountVectorizer vocab."""
    from sklearn.feature_extraction.text import CountVectorizer

    vectorizer = CountVectorizer(max_features=vocab_size - 2)
    vectorizer.fit(train_texts)
    vocab = vectorizer.vocabulary_
    analyze = vectorizer.build_analyzer()

    def encode(texts):
        ids = torch.zeros((len(texts), max_length), dtype=torch.long)
        for i, text in enumerate(texts):
            tokens = analyze(text)[:max_length]
            ids[i, :len(tokens)] = torch.tensor([vocab.get(t, -1) + 2 for t in tokens])
        mask = ids.ne(0)
        return ids, mask

    train_ids, train_mask = encode(train_texts)
    val_ids, val_mask = encode(val_texts)
    test_ids, test_mask = encode(test_texts)

    train_ds = TensorDataset(train_ids, train_mask, torch.tensor(train_labels, dtype=torch.long))
    val_ds = TensorDataset(val_ids, val_mask, torch.tensor(val_labels, dtype=torch.long))
    test_ds = TensorDataset(test_ids, test_mask, torch.tensor(test_labels, dtype=torch.long))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size * 2, shuffle=False, num_workers=0)

    return train_loader, val_loader, test_loader, len(vocab) + 2


def run_experiment(dataset: str, noise_rate: float, noise_type: str, seed: int,
                   epochs: int, batch_size: int, model_type: str, output_path: str,
                   max_length: int = 256, vocab_size: int = 20000,
                   embed_dim: int = 300, hidden_dim: int = 512, num_layers: int = 2):
    """Run a single LSTM+Attention experiment with label noise."""
    set_seed(seed)
    configure_cache()

    # Load dataset splits
    splits = load_dataset_splits(dataset)
    train_texts = splits["train"]["text"]
    train_labels = np.array(splits["train"]["label"])
    val_texts = splits["validation"]["text"]
    val_labels = np.array(splits["validation"]["label"])
    test_texts = splits["test"]["text"]
    test_labels = np.array(splits["test"]["label"])

    num_classes = int(max(train_labels.max(), test_labels.max())) + 1
    class_names = [str(i) for i in range(num_classes)]

    # Apply label noise to training labels only
    noisy_train_labels, realized_rate = make_noisy_labels(
        texts=train_texts,
        labels=train_labels,
        n_classes=num_classes,
        noise_type=noise_type,
        rate=noise_rate,
        seed=seed,
    )
    noisy_train_labels = np.asarray(noisy_train_labels, dtype=int)

    # Build data loaders
    train_loader, val_loader, test_loader, actual_vocab_size = build_loaders(
        train_texts, noisy_train_labels.tolist(),
        val_texts, val_labels.tolist(),
        test_texts, test_labels.tolist(),
        vocab_size=vocab_size,
        batch_size=batch_size,
        max_length=max_length,
    )

    # Create model
    config = NeuralModelConfig(
        name=model_type,
        vocab_size=actual_vocab_size,
        num_classes=num_classes,
        embed_dim=embed_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=0.3,
        bidirectional=True,
        max_length=max_length,
    )
    model = create_model(model_type, config)

    # Train
    train_config = TrainingConfig(
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=2e-3,
        weight_decay=0.01,
        optimizer="adamw",
        scheduler="linear",
        warmup_ratio=0.1,
        early_stopping_patience=3,
        early_stopping_metric="val_macro_f1",
        mixed_precision=True,
        device="auto",
        seed=seed,
        output_dir=str(RESULTS_DIR),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_config.learning_rate, weight_decay=train_config.weight_decay)

    num_training_steps = len(train_loader) * epochs
    warmup_steps = int(train_config.warmup_ratio * num_training_steps)
    from transformers import get_linear_schedule_with_warmup
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, num_training_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=train_config.mixed_precision and device.type == "cuda")

    best_val_f1 = -1.0
    best_state = None
    history = []

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        for input_ids, attention_mask, labels in train_loader:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=train_config.mixed_precision and device.type == "cuda"):
                logits = model(input_ids, attention_mask)
                loss = torch.nn.functional.cross_entropy(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            epoch_loss += loss.item()

        # Evaluate
        model.eval()
        val_preds, val_trues = [], []
        val_loss = 0.0
        with torch.no_grad():
            for input_ids, attention_mask, labels in val_loader:
                input_ids = input_ids.to(device)
                attention_mask = attention_mask.to(device)
                labels = labels.to(device)
                with torch.amp.autocast("cuda", enabled=train_config.mixed_precision and device.type == "cuda"):
                    logits = model(input_ids, attention_mask)
                    loss = torch.nn.functional.cross_entropy(logits, labels)
                preds = logits.argmax(dim=1).cpu().numpy()
                val_preds.extend(preds)
                val_trues.extend(labels.cpu().numpy())
                val_loss += loss.item()

        metrics = compute_classification_metrics(
            np.array(val_trues), np.array(val_preds), labels=list(range(num_classes))
        )
        metrics["loss"] = val_loss / max(len(val_loader), 1)
        metrics["epoch"] = epoch
        metrics["train_loss"] = epoch_loss / max(len(train_loader), 1)
        history.append(metrics)

        if metrics["macro_f1"] > best_val_f1:
            best_val_f1 = metrics["macro_f1"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    # Restore best and test
    if best_state:
        model.load_state_dict(best_state)

    model.eval()
    test_preds, test_trues = [], []
    test_loss = 0.0
    with torch.no_grad():
        for input_ids, attention_mask, labels in test_loader:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)
            with torch.amp.autocast("cuda", enabled=train_config.mixed_precision and device.type == "cuda"):
                logits = model(input_ids, attention_mask)
                loss = torch.nn.functional.cross_entropy(logits, labels)
            preds = logits.argmax(dim=1).cpu().numpy()
            test_preds.extend(preds)
            test_trues.extend(labels.cpu().numpy())
            test_loss += loss.item()

    test_metrics = compute_classification_metrics(
        np.array(test_trues), np.array(test_preds), labels=list(range(num_classes))
    )
    test_metrics["loss"] = test_loss / max(len(test_loader), 1)

    result = {
        "dataset": dataset,
        "model_type": model_type,
        "noise_type": noise_type,
        "noise_rate": noise_rate,
        "realized_noise_rate": realized_rate,
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "num_classes": num_classes,
        "vocab_size": actual_vocab_size,
        "device": str(device),
        "history": history,
        "best_val_macro_f1": best_val_f1,
        "test_metrics": test_metrics,
        "class_names": class_names,
    }

    # Save results
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w") as f:
        json.dump(result, f, indent=2)

    print(json.dumps({
        "dataset": dataset,
        "model": model_type,
        "noise_rate": noise_rate,
        "realized_noise_rate": realized_rate,
        "best_val_macro_f1": round(best_val_f1, 4),
        "test_accuracy": round(test_metrics["accuracy"], 4),
        "test_macro_f1": round(test_metrics["macro_f1"], 4),
        "test_weighted_f1": round(test_metrics["weighted_f1"], 4),
    }, indent=2))

    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=str, default="sst5",
                        help="sst5, goemotions, or your own .csv/.jsonl/.parquet file")
    parser.add_argument("--model", type=str, default="lstm_attention",
                        choices=["lstm_attention", "lstm", "rnn", "gru"],
                        help="Model type to train")
    parser.add_argument("--noise-type", type=str, default="paper_shuffle",
                        choices=["symmetric", "paper_shuffle", "ordinal", "centroid", "asymmetric"],
                        help="Noise injection type")
    parser.add_argument("--noise-rate", type=float, default=0.2, help="Requested noise rate")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--epochs", type=int, default=10, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--embed-dim", type=int, default=300, help="Embedding dim")
    parser.add_argument("--hidden-dim", type=int, default=512, help="Hidden dim")
    parser.add_argument("--num-layers", type=int, default=2, help="LSTM layers")
    parser.add_argument("--max-length", type=int, default=256, help="Max sequence length")
    parser.add_argument("--vocab-size", type=int, default=20000, help="Vocab size")
    parser.add_argument("--output", type=str, default=None, help="Output JSON path")
    args = parser.parse_args()

    if args.output is None:
        args.output = str(RESULTS_DIR / f"lstm_attention_{Path(args.dataset).stem}_{args.model}_"
                                        f"noise{args.noise_rate}_seed{args.seed}.json")

    run_experiment(
        dataset=args.dataset,
        noise_rate=args.noise_rate,
        noise_type=args.noise_type,
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        model_type=args.model,
        output_path=args.output,
        max_length=args.max_length,
        vocab_size=args.vocab_size,
        embed_dim=args.embed_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
    )


def _exit_without_dll_teardown():
    """End a successful run without freeing the model or unloading DLLs.

    After cuDNN LSTM training on Windows the process can die with 0xC0000409
    during that teardown, after all results are saved.
    """
    import ctypes

    sys.stdout.flush()
    sys.stderr.flush()
    kernel32 = ctypes.windll.kernel32
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    kernel32.TerminateProcess(kernel32.GetCurrentProcess(), 0)


if __name__ == "__main__":
    main()
    if sys.platform == "win32" and torch.cuda.is_available():
        _exit_without_dll_teardown()
