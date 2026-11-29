"""Run matched LANE experiments from the command line."""
import argparse
from pathlib import Path

from core.data import SOURCES, load_data
from core.experiments import PRESETS, run_comparison
from core.noise import KINDS
from core.paper import paper_comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=SOURCES[0], choices=SOURCES)
    parser.add_argument("--path", "--zip", dest="path", type=Path)
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--max-train", type=int, default=0)
    parser.add_argument("--max-eval", type=int, default=0)
    parser.add_argument("--noise", default="paper_shuffle", choices=KINDS)
    parser.add_argument("--rates", nargs="+", type=float, default=[0, .2])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--tau", type=float, default=.05)
    parser.add_argument("--configs", nargs="+", choices=PRESETS,
                        default=["CE baseline", "LANE (local adaptation)"])
    parser.add_argument("--backbone", default="bow")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--aug-factor", type=int, default=1)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--out", type=Path, default=Path("results/cli_results.csv"))
    args = parser.parse_args()
    try:
        data = load_data(args.dataset, args.path, args.max_train, args.max_eval,
                         args.split_seed, args.text_column, args.label_column)
        results = None
        for message, completed in run_comparison(
            data, args.configs, args.rates, args.seeds, args.noise, args.gamma, args.tau,
            backbone=args.backbone, epochs=args.epochs, batch_size=args.batch_size,
            aug_factor=args.aug_factor, device=args.device,
        ):
            print(message, flush=True)
            if completed is not None:
                results = completed
        reference = paper_comparison(data, results)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(args.out, index=False)
        print(f"Run results saved to {args.out}")
        if not reference.empty:
            comparison_path = args.out.with_name(f"{args.out.stem}_paper.csv")
            reference.to_csv(comparison_path, index=False)
            print(f"Paper comparison saved to {comparison_path}")
    except (ValueError, OSError, ImportError) as error:
        parser.exit(1, f"LANE Lab: {error}\n")


if __name__ == "__main__":
    main()
