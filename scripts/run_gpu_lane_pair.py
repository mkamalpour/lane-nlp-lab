"""Compare BERT cross-entropy and LANE on matched SST-5 or GoEmotions examples."""
import argparse
import gc
import json
import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nlp_lab.utils.paths import configure_cache

configure_cache()

import torch
from sklearn.model_selection import train_test_split

from nlp_lab.data.datasets import load_dataset_splits
from nlp_lab.data.noise import make_noisy_labels
from nlp_lab.models.lane import LANEConfig, run_lane_experiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-size", type=int, default=128)
    parser.add_argument("--eval-size", type=int, default=128, help="Use 0 for full held-out splits.")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--trainable-bert-layers", type=int, choices=range(1, 13), default=2)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--noise-rate", type=float, default=.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dataset", default="sst5", help="sst5, goemotions, or your own .csv/.jsonl/.parquet file")
    parser.add_argument("--max-length", type=int, default=48)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.train_size, args.eval_size) < 0 or min(args.epochs, args.batch_size) < 1:
        parser.error("Use nonnegative split sizes and positive epoch and batch counts.")
    if not 0 <= args.noise_rate <= 1 or args.learning_rate <= 0:
        parser.error("Use a noise rate between 0 and 1 and a positive learning rate.")
    if not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment.")

    splits = load_dataset_splits(args.dataset)
    names = sorted(splits["train"].label.unique())
    mapping = {label: index for index, label in enumerate(names)}

    def prepare(split, size):
        frame = splits[split]
        if 0 < size < len(frame):
            frame, _ = train_test_split(frame, train_size=size, random_state=0, stratify=frame.label)
        return frame.text.tolist(), frame.label.map(mapping).to_numpy(dtype=int)

    train_x, train_y = prepare("train", args.train_size)
    val_x, val_y = prepare("validation", args.eval_size)
    test_x, test_y = prepare("test", args.eval_size)
    noisy, realized = make_noisy_labels(
        train_x, train_y, len(names), "paper_shuffle", args.noise_rate, args.seed,
    )

    with args.output.open("x", encoding="utf-8") as output:
        for variant in ("ce", "lane"):
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            started = perf_counter()
            config = LANEConfig(
                variant=variant, backbone="bert-base-uncased", num_classes=len(names),
                batch_size=args.batch_size, epochs=args.epochs, max_length=args.max_length,
                seed=args.seed, device="cuda", stat_scope="historical", num_workers=0,
                learning_rate=args.learning_rate,
                mixed_precision=not args.fp32,
                trainable_bert_layers=args.trainable_bert_layers,
            )
            result = run_lane_experiment(
                config, train_x, train_y, val_x, val_y, test_x, test_y, noisy,
                None, list(map(str, names)),
            )
            torch.cuda.synchronize()
            row = {
                "variant": variant, "train_rows": len(train_y), "validation_rows": len(val_y),
                "test_rows": len(test_y), "seed": args.seed, "epochs": args.epochs,
                "batch_size": args.batch_size, "max_length": config.max_length,
                "trainable_bert_layers": args.trainable_bert_layers,
                "requested_noise": args.noise_rate, "realized_noise": float(realized),
                "learning_rate": args.learning_rate, "augmentation": "none",
                "mixed_precision": config.mixed_precision,
                "seconds": perf_counter() - started,
                "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
                "noise_auc": result["alm_auc"],
                "precision_at_5pct": result["precision_at_5pct"],
                **{name: float(result["test_metrics"][name]) for name in ("accuracy", "macro_f1", "weighted_f1")},
            }
            output.write(json.dumps(row) + "\n")
            output.flush()
            print(row, flush=True)


if __name__ == "__main__":
    main()
