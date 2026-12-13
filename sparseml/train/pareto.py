"""Measure the Fashion-MNIST sparsity–accuracy trade-off with matched runs."""

import csv

from .pruned_fashion_mnist import run, training_parser, validate_schedule
from .reporting import draw_chart


def main():
    parser = training_parser(__doc__, "results/fashion_mnist/pareto")
    parser.add_argument("--targets", type=float, nargs="+", default=[0, 0.5, 0.75, 0.9, 0.95])
    args = parser.parse_args()
    validate_schedule(parser, args)
    if any(not 0 <= target <= 1 for target in args.targets):
        parser.error("Each target must be between 0 and 1.")

    # One shared dense control. Each pruned run starts from the same seed,
    # model initialization, split, and mini-batch sequence.
    rows = []
    dense = run("dense", args, 0)
    for target in sorted(set(args.targets) | {0}):
        methods = ("magnitude", "fisher") if target else ("dense",)
        for method in methods:
            result = run(method, args, target) if target else dense
            rows.append({
                "method": method,
                "seed": args.seed,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "learning_rate": args.learning_rate,
                "first_prune_epoch": args.first_prune if target else "",
                "last_prune_epoch": args.last_prune if target else "",
                "target_sparsity": target,
                "achieved_sparsity": result["sparsity"],
                "total_weights": result["total_weights"],
                "masked_weights": result["masked_weights"],
                "exact_zero_weights": result["exact_zero_weights"],
                "test_loss": result["test_loss"],
                "test_accuracy": result["test_accuracy"],
                "accuracy_drop_pp": 100 * (dense["test_accuracy"] - result["test_accuracy"]),
            })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    destination = args.output_dir / "sparsity_accuracy.csv"
    with destination.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Raw sweep results saved to {destination}", flush=True)
    draw_chart("pareto", destination)


if __name__ == "__main__":
    main()
