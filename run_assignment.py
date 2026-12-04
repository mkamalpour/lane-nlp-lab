"""Run resumable experiments on both assignment datasets."""
import argparse
import json

import numpy as np
import torch

from core.assignment_report import DATASETS, LANE, ROOT, SIGMOID, SUITES, read_suite, write_report
from core.classic import DEFAULT_MODELS, run_classic
from core.data import load_data
from core.experiments import PRESETS
from core.lane import LaneConfig, train_lane
from core.noise import class_similarity, make_noisy, needs_similarity


BASE = "CE baseline"


def save(path, result):
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(result, allow_nan=False) + "\n")


def classic_suite(path, data, kinds, completed, suite):
    dataset = data["name"]
    small = suite == "classic-quick"
    extra = suite in ("classic-extra", "classic-quick")
    models = ["kNN", "Decision Tree", "Random Forest"] if extra else DEFAULT_MODELS
    fixed = {"kNN": 15, "Decision Tree": 10, "Random Forest": 12} if small else None
    seeds = [0] if small else [0, 1, 2]
    for kind in kinds:
        key = [dataset, kind, "extra" if extra else "core"]
        if tuple(key) in completed:
            continue
        rates = [.2] if small else {"symmetric": [0, .1, .2, .4], "paper_shuffle": [.2, .4]}.get(kind, [.1, .2, .4])
        solver = "saga" if dataset == DATASETS[1] else "lbfgs"
        for message, table in run_classic(data, models, rates, seeds, kind, tune=not small,
                                          logistic_solver=solver, fixed_params=fixed):
            print(dataset, kind, message, flush=True)
        save(path, {"key": key, "runs": table.to_dict("records"),
                    "confusions": table.attrs["confusions"].to_dict("records")})


def neural_suite(path, data, suite, completed, args):
    dataset = data["name"]
    semantic = "ordinal" if dataset == DATASETS[0] else "centroid"
    train = data["train"]
    texts, labels = train.text.tolist(), train.label.values
    n_classes = data["n_classes"]
    sim = None
    if suite == "bert":
        groups = [("paper_shuffle", [.2], [BASE, LANE, SIGMOID])]
        seeds = [0]
        settings = {"backbone": args.model, "epochs": 1, "batch_size": 8, "max_len": 64}
    elif suite == "bert-full":
        groups = [("paper_shuffle", [0, .2, .4], [BASE, LANE, SIGMOID])]
        seeds = list(range(5))
        settings = {"backbone": args.model, "epochs": args.epochs, "batch_size": args.batch_size,
                    "max_len": 64, "stat_scope": "historical", "aug_factor": args.aug_factor}
    elif suite == "wheel":
        groups = [("emotion_wheel", [.2], [BASE, LANE, SIGMOID])]
        seeds = list(range(5))
        settings = {"backbone": "bow", "epochs": 4, "batch_size": 128}
    else:
        groups = [("paper_shuffle", [0, .2, .4], [BASE, LANE, SIGMOID]),
                  (semantic, [.2], [BASE, LANE, SIGMOID]),
                  ("paper_shuffle", [0, .2], ["LANE-sim (AUM weights)", "LANE-alm (no weighting)",
                                               "AUM-drop (simplified)", "LANE without contrastive loss [idea]"])]
        seeds = list(range(5))
        settings = {"backbone": "bow", "epochs": 4, "batch_size": 128}
    if args.seeds:
        seeds = list(dict.fromkeys(args.seeds))
    for kind, rates, methods in groups:
        for rate in rates:
            for seed in seeds:
                pending = [method for method in methods if (dataset, kind, rate, seed, method) not in completed]
                if not pending:
                    continue
                if sim is None and needs_similarity(kind, data["mode"]):
                    sim = class_similarity(texts, labels, n_classes)
                noisy, realised = make_noisy(texts, labels, n_classes, kind, rate, seed,
                                              sim=sim, mode=data["mode"])
                for method in pending:
                    key = [dataset, kind, rate, seed, method]
                    print(key, flush=True)
                    cfg = LaneConfig(**settings, seed=seed, device=args.device, fused_optimizer=args.fused_optimizer,
                                     **PRESETS[method])
                    for event, result in train_lane(cfg, data, noisy):
                        if event == "log":
                            print(result, flush=True)
                    changed = result["noisy"]
                    weights = {
                        name: np.histogram(result["weights"][mask], bins=np.linspace(0, 1, 11))[0].tolist()
                        for name, mask in (("changed", changed), ("unchanged", ~changed))
                    }
                    metrics = {name: value if np.isfinite(value) else None
                               for name, value in result["best"].items()}
                    save(path, {"key": key, "realised": realised, "metrics": metrics,
                                "auc": result["alm_auc"], "precision_at_5pct": result["precision_at_5pct"],
                                "weights": weights, "confusion": result["confusion_matrix"].tolist(),
                                "labels": data["names"], "config": result["config"],
                                "device": result["resolved_device"], "seconds": result["seconds"],
                                "splits": {split: len(data[split]) for split in ("train", "val", "test")}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=[*SUITES, "report"])
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--fused-optimizer", action="store_true", help="Use the local PyTorch fused AdamW kernel")
    parser.add_argument("--seeds", type=int, nargs="+", choices=range(5), help="Restrict the run to these seeds")
    parser.add_argument("--shard", type=int, choices=range(1, 10), help="Write a separate checkpoint for parallel seeds")
    parser.add_argument("--model", default="bert-base-uncased", help="Hugging Face ID or local BERT snapshot")
    parser.add_argument("--epochs", type=int, default=6, help="Epoch count for bert-full")
    parser.add_argument("--batch-size", type=int, default=8, help="Original examples per bert-full batch")
    parser.add_argument("--aug-factor", type=int, default=1, help="Augmented copies per bert-full example")
    args = parser.parse_args()
    if args.suite == "report":
        write_report()
        return
    if args.threads < 1:
        parser.error("--threads must be at least one")
    if min(args.epochs, args.batch_size) < 1:
        parser.error("--epochs and --batch-size must be positive")
    if args.aug_factor < 0:
        parser.error("--aug-factor must be nonnegative")
    if (args.seeds or args.shard) and args.suite not in ("bow", "wheel", "bert-full"):
        parser.error("--seeds and --shard apply to bow, wheel and bert-full")
    if args.shard and not args.seeds:
        parser.error("--shard requires a distinct --seeds list")
    torch.set_num_threads(args.threads)
    part = f".part-{args.shard}" if args.shard else ""
    path = ROOT / "results" / f"assignment-{args.suite}{part}.jsonl"
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        with path.open("rb+") as file:
            written = file.read()
            if written and not written.endswith(b"\n"):
                file.truncate(written.rfind(b"\n") + 1)
    prior = read_suite(args.suite)
    if args.suite == "bert-full":
        expected = {"backbone": args.model, "epochs": args.epochs, "batch_size": args.batch_size,
                    "device": args.device, "fused_optimizer": args.fused_optimizer,
                    "aug_factor": args.aug_factor, "stat_scope": "historical"}
        if any(any(row["config"].get(key) != value for key, value in expected.items()) for row in prior):
            parser.error("bert-full checkpoints use a different model, training budget, device or optimizer")
    completed = {tuple(row["key"]) for row in prior}
    limits = {"max_train": 128, "max_eval": 128} if args.suite == "bert" else {}
    for dataset in (DATASETS[1:] if args.suite in ("wheel", "classic-quick") else DATASETS):
        data = load_data(dataset, **limits)
        if args.suite.startswith("classic"):
            semantic = "ordinal" if dataset == DATASETS[0] else "centroid"
            kinds = {"classic-shuffle": ["paper_shuffle"],
                     "classic-quick": ["asymmetric", semantic]}.get(args.suite, ["symmetric", "asymmetric", semantic])
            classic_suite(path, data, kinds, completed, args.suite)
        else:
            neural_suite(path, data, args.suite, completed, args)


if __name__ == "__main__":
    main()
