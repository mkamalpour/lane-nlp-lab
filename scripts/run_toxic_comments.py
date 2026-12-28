"""Multilabel text classification with FastText and recurrent models.

Follows Basheer et al., IET Software 2026: FastText 300d, two-layer BiLSTM and
Bahdanau attention, with CNN, LSTM, BiGRU and BiLSTM baselines.

The defaults are the Jigsaw toxic comment columns. Any CSV with a text column and
one or more 0/1 label columns works through --text-column and --labels.

Usage:
    python scripts/run_toxic_comments.py --data train.csv --vectors wiki-news-300d-1M-subword.vec.zip
    python scripts/run_toxic_comments.py --data mine.csv --text-column text --labels sports politics
"""

import argparse
import io
import json
import os
import re
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (f1_score, hamming_loss, precision_recall_fscore_support,
                             roc_auc_score)
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nlp_lab.training.trainer import set_seed
from nlp_lab.utils.paths import RESULTS_DIR, configure_cache

LABELS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
MODELS = ["cnn", "lstm", "bigru", "bilstm", "bilstm_attention"]
_KEEP_ALIVE = []  # freeing a trained cuDNN model can crash on Windows


def english_stopwords():
    """NLTK's list, read from NLTK_DATA when the nltk package is not installed."""
    try:
        from nltk.corpus import stopwords
        return set(stopwords.words("english"))
    except ImportError:
        root = os.environ.get("NLTK_DATA")
        path = Path(root or "") / "corpora" / "stopwords" / "english"
        if not root or not path.is_file():
            raise SystemExit("Install nltk, or set NLTK_DATA to a folder with the stopwords corpus.")
        return set(path.read_text(encoding="utf-8").split())


def clean_texts(texts):
    """Lowercase, drop links and punctuation, remove stop words, lemmatize."""
    stop = english_stopwords()
    try:
        from nltk.stem import WordNetLemmatizer
        lemmatizer = WordNetLemmatizer()
        lemmatizer.lemmatize("tests")
        lemma, lemmatized = lemmatizer.lemmatize, True
    except (ImportError, LookupError):
        lemma, lemmatized = (lambda word: word), False
    cache = {}
    cleaned = []
    for text in texts:
        text = re.sub(r"https?://\S+|www\.\S+", " ", str(text).lower())
        words = re.sub(r"[^a-z\s]", " ", text).split()
        row = []
        for word in words:
            if word not in stop:
                if word not in cache:
                    cache[word] = lemma(word)
                row.append(cache[word])
        cleaned.append(row)
    return cleaned, lemmatized


def encode(rows, vocab, max_length):
    ids = np.zeros((len(rows), max_length), dtype=np.int64)
    for i, row in enumerate(rows):
        codes = [vocab.get(word, 1) for word in row[:max_length]] or [1]
        ids[i, :len(codes)] = codes
    return torch.from_numpy(ids)


def load_vectors(path, vocab, dim=300):
    """Read the needed rows of a .vec file (plain or inside a .zip)."""
    matrix = np.random.default_rng(0).normal(0, 0.1, (len(vocab) + 2, dim)).astype("float32")
    matrix[0] = 0
    if path is None:
        return torch.from_numpy(matrix), 0
    path = Path(path)
    found = 0
    if path.suffix == ".zip":
        archive = zipfile.ZipFile(path)
        stream = io.TextIOWrapper(archive.open(archive.namelist()[0]), encoding="utf-8", errors="ignore")
    else:
        stream = open(path, encoding="utf-8", errors="ignore")
    with stream:
        for line in stream:
            word, _, values = line.partition(" ")
            index = vocab.get(word)
            if index is not None:
                vector = np.array(values.split(), dtype="float32")
                if vector.size == dim:
                    matrix[index] = vector
                    found += 1
    return torch.from_numpy(matrix), found


class ToxicModel(nn.Module):
    def __init__(self, kind, vectors, outputs):
        super().__init__()
        self.kind = kind
        self.embedding = nn.Embedding.from_pretrained(vectors.clone(), freeze=False, padding_idx=0)
        self.embedding_dropout = nn.Dropout(0.2)
        if kind == "cnn":
            self.convs = nn.ModuleList(nn.Conv1d(vectors.shape[1], 128, k, padding=k // 2) for k in (3, 4, 5))
            size = 384
        else:
            bidirectional = kind != "lstm"
            cell = nn.GRU if kind == "bigru" else nn.LSTM
            self.rnn = cell(vectors.shape[1], 256, num_layers=2, batch_first=True,
                            dropout=0.3, bidirectional=bidirectional)
            size = 512 if bidirectional else 256
        if kind == "bilstm_attention":
            self.project = nn.Linear(size, 128)
            self.score = nn.Linear(128, 1, bias=False)
        self.head = nn.Sequential(
            nn.LayerNorm(size), nn.Linear(size, 256), nn.GELU(), nn.Dropout(0.4),
            nn.Linear(256, 128), nn.GELU(), nn.Dropout(0.3), nn.Linear(128, outputs))

    def forward(self, ids):
        mask = ids != 0
        x = self.embedding_dropout(self.embedding(ids))
        if self.kind == "cnn":
            x = x.transpose(1, 2)
            return self.head(torch.cat([torch.relu(conv(x)).amax(dim=2) for conv in self.convs], dim=1))
        lengths = mask.sum(1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        output, hidden = self.rnn(packed)
        if self.kind == "bilstm_attention":
            states, _ = nn.utils.rnn.pad_packed_sequence(output, batch_first=True, total_length=ids.shape[1])
            scores = self.score(torch.tanh(self.project(states))).squeeze(-1)
            weights = torch.softmax(scores.float().masked_fill(~mask, float("-inf")), dim=1)
            return self.head((states * weights.unsqueeze(-1)).sum(1))
        if isinstance(hidden, tuple):
            hidden = hidden[0]
        last = hidden[-1] if self.kind == "lstm" else torch.cat([hidden[-2], hidden[-1]], dim=1)
        return self.head(last)


@torch.no_grad()
def predict(model, ids, device, batch_size):
    model.eval()
    return np.concatenate([torch.sigmoid(model(ids[i:i + batch_size].to(device))).float().cpu().numpy()
                           for i in range(0, len(ids), batch_size)])


def scores_at(truth, probabilities, thresholds, names):
    predicted = (probabilities >= thresholds).astype(int)
    # labels= keeps a single label column from being read as a two-class problem
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predicted, average=None, zero_division=0, labels=range(len(names))) if len(names) > 1 else \
        precision_recall_fscore_support(truth, predicted, average=None, zero_division=0, labels=[1])
    return {
        "hamming_loss": float(hamming_loss(truth, predicted)),
        "micro_f1": float(f1_score(truth, predicted, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(truth, predicted, average="macro", zero_division=0)),
        "macro_roc_auc": float(roc_auc_score(truth, probabilities, average="macro")),
        "per_label": {name: {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(s)}
                      for name, p, r, f, s in zip(names, precision, recall, f1, support)},
    }


def best_thresholds(truth, probabilities):
    """One threshold per label, chosen on validation data only."""
    grid = np.arange(0.05, 0.96, 0.05)
    return np.array([max(grid, key=lambda t: f1_score(truth[:, i], probabilities[:, i] >= t, zero_division=0))
                     for i in range(truth.shape[1])])


def train_model(kind, vectors, data, args, device):
    set_seed(args.seed)
    (train_ids, train_y), (val_ids, val_y), (test_ids, test_y) = data
    model = ToxicModel(kind, vectors, train_y.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    steps = (len(train_ids) + args.batch_size - 1) // args.batch_size
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=2e-3, epochs=args.epochs,
                                                    steps_per_epoch=steps)
    loss_function = nn.BCEWithLogitsLoss()
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    targets = torch.from_numpy(train_y.astype("float32")) * 0.95 + 0.025  # label smoothing
    best, best_state, waited, history = -1.0, None, 0, []
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for batch in torch.randperm(len(train_ids)).split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp):
                loss = loss_function(model(train_ids[batch].to(device)), targets[batch].to(device))
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total += loss.item() * len(batch)
        auc = roc_auc_score(val_y, predict(model, val_ids, device, args.batch_size), average="macro")
        history.append({"epoch": epoch, "train_loss": total / len(train_ids), "val_roc_auc": float(auc)})
        print(f"{kind} epoch {epoch}: loss {total / len(train_ids):.4f} val_auc {auc:.4f}", flush=True)
        if auc > best:
            best, waited = auc, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
            if waited >= args.patience:
                break
    model.load_state_dict(best_state)
    val_probabilities = predict(model, val_ids, device, args.batch_size)
    test_probabilities = predict(model, test_ids, device, args.batch_size)
    thresholds = best_thresholds(val_y, val_probabilities)
    _KEEP_ALIVE.append((model, optimizer))
    return {
        "test": scores_at(test_y, test_probabilities, 0.5, args.labels),
        "test_tuned_thresholds": scores_at(test_y, test_probabilities, thresholds, args.labels),
        "thresholds": thresholds.round(2).tolist(),
        "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "seconds": round(time.time() - started, 1),
        "history": history,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True,
                        help="CSV with a text column and 0/1 label columns")
    parser.add_argument("--text-column", default="comment_text")
    parser.add_argument("--labels", nargs="+", default=LABELS, help="0/1 label columns")
    parser.add_argument("--vectors", type=Path, help="FastText .vec or .vec.zip; random vectors if omitted")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--vocab-size", type=int, default=60000)
    parser.add_argument("--max-length", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=RESULTS_DIR / "toxic" / "toxic_results.json")
    args = parser.parse_args()
    configure_cache()

    frame = pd.read_csv(args.data)
    missing = [c for c in [args.text_column, *args.labels] if c not in frame.columns]
    if missing:
        parser.error(f"{args.data} lacks columns: {', '.join(missing)}")
    rows, lemmatized = clean_texts(frame[args.text_column])
    labels = frame[args.labels].to_numpy(dtype=int)
    if not np.isin(labels, (0, 1)).all():
        parser.error("Label columns must hold only 0 and 1.")

    order = np.random.default_rng(args.seed).permutation(len(frame))
    cut_train, cut_val = int(0.70 * len(frame)), int(0.85 * len(frame))
    parts = order[:cut_train], order[cut_train:cut_val], order[cut_val:]
    counts = Counter(word for i in parts[0] for word in rows[i])
    vocab = {word: i for i, (word, _) in enumerate(counts.most_common(args.vocab_size - 2), start=2)}
    vectors, found = load_vectors(args.vectors, vocab)
    print(f"rows {len(frame)} vocab {len(vocab)} vectors found {found} lemmatized {lemmatized}", flush=True)
    data = [(encode([rows[i] for i in part], vocab, args.max_length), labels[part]) for part in parts]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    result = {
        "rows": len(frame), "split": [len(p) for p in parts], "seed": args.seed,
        "vocabulary": len(vocab), "vectors_found": found, "lemmatized": lemmatized,
        "device": str(device), "models": {},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for kind in args.models:
        result["models"][kind] = train_model(kind, vectors, data, args, device)
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        test = result["models"][kind]["test"]
        print(f"{kind}: micro_f1 {test['micro_f1']:.4f} macro_f1 {test['macro_f1']:.4f} "
              f"roc_auc {test['macro_roc_auc']:.4f} hamming {test['hamming_loss']:.4f}", flush=True)


def _exit_without_dll_teardown():
    """End a successful run without the cuDNN teardown that crashes on Windows."""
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
