# CPU neural pilot

This recipe reproduces the six newly measured runs in the [report](REPORT.md#cpu-neural-pilot). Run the following in PowerShell from the repository root. It runs the Python block below against the existing prepared datasets and prints the scores.

```powershell
& H:\Lane_cache\env\python.exe -B -c "from pathlib import Path; import re; source = Path('docs/CPU_PILOT.md').read_text(encoding='utf-8-sig'); exec(re.search(r'(?ms)^\x60{3}python\n(.*?)^\x60{3}$', source).group(1))"
```

```python
import numpy as np
import torch
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from lane_lab.data.datasets import load_dataset_splits
from lane_lab.data.noise import make_noisy_labels
from lane_lab.models.neural import NeuralModelConfig, create_model
from lane_lab.training.trainer import set_seed


def encode(texts, vectorizer):
    tokenize = vectorizer.build_analyzer()
    vocab = vectorizer.vocabulary_
    ids = np.zeros((len(texts), 48), dtype=np.int64)
    for i, text in enumerate(texts):
        tokens = [vocab.get(token, -1) + 2 for token in tokenize(text)[:48]]
        ids[i, :len(tokens)] = tokens
    return torch.from_numpy(ids)


def predict(model, ids):
    model.eval()
    with torch.no_grad():
        return torch.cat([
            model(batch, batch.ne(0)).argmax(1) for batch in ids.split(128)
        ]).numpy()


def run(dataset):
    splits = load_dataset_splits(dataset)
    frame = splits["train"]
    train, _ = train_test_split(frame, train_size=4096, stratify=frame.label, random_state=0)
    label_map = {label: i for i, label in enumerate(sorted(frame.label.unique()))}
    texts = train.text.tolist()
    labels = train.label.map(label_map).to_numpy(dtype=int)
    noisy, realized = make_noisy_labels(texts, labels, len(label_map), "paper_shuffle", .2, 0)
    vectorizer = CountVectorizer(max_features=8000, token_pattern=r"(?u)\b\w+\b").fit(texts)
    training = TensorDataset(encode(texts, vectorizer), torch.as_tensor(noisy, dtype=torch.long))
    val_ids = encode(splits["validation"].text.tolist(), vectorizer)
    test_ids = encode(splits["test"].text.tolist(), vectorizer)
    val_y = splits["validation"].label.map(label_map).to_numpy(dtype=int)
    test_y = splits["test"].label.map(label_map).to_numpy(dtype=int)

    for kind in ("cnn", "rnn", "lstm"):
        set_seed(0)
        config = NeuralModelConfig(
            name=kind, num_classes=len(label_map), vocab_size=len(vectorizer.vocabulary_) + 2,
            max_length=48, embed_dim=32, hidden_dim=32,
        )
        model = create_model(kind, config)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
        loader = DataLoader(
            training, batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(0)
        )
        best, selected = -1, None
        for _ in range(3):
            model.train()
            for batch, target in loader:
                optimizer.zero_grad()
                loss = torch.nn.functional.cross_entropy(model(batch, batch.ne(0)), target)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
            score = f1_score(val_y, predict(model, val_ids), average="macro", zero_division=0)
            if score > best:
                best = score
                selected = {key: value.detach().clone() for key, value in model.state_dict().items()}

        model.load_state_dict(selected)
        pred = predict(model, test_ids)
        accuracy = accuracy_score(test_y, pred)
        macro = f1_score(test_y, pred, average="macro", zero_division=0)
        weighted = f1_score(test_y, pred, average="weighted", zero_division=0)
        print(f"{dataset} {kind.upper()} {realized:.2%} {accuracy:.2%} {macro:.2%} {weighted:.2%}")


torch.set_num_threads(2)
torch.set_num_interop_threads(1)
for dataset in ("sst5", "goemotions"):
    run(dataset)
```

The output columns are dataset, classifier, realized noise, accuracy, macro-F1 and weighted F1. The scores are specific to the prepared splits, CPU environment and seed. The archived full-split TF-IDF comparison uses three seeds and a separate symmetric-noise condition.
