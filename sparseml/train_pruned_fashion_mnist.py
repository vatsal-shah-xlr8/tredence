"""Compare dense, magnitude, and Fisher pruning on Fashion-MNIST."""

import argparse
import json
from pathlib import Path

import numpy as np

from .datasets import load_fashion_mnist
from .layers import Linear, fashion_mlp
from .prune import cubic_budget, fisher_scores, prune_to_count
from .training import evaluate, fit, report_history


def run(method, args):
    # Recreate the Part 2 seed and RNG sequence in every arm.
    rng = np.random.default_rng(args.seed)
    training, validation, test = load_fashion_mnist(args.fashion_mnist_dir, rng)
    model = fashion_mlp(rng)
    weights = tuple(layer.weight for layer in model.layers if isinstance(layer, Linear))
    total = sum(weight.data.size for weight in weights)
    target = int(np.ceil(args.sparsity * total)) if method != "dense" else 0
    calibration_rng = np.random.default_rng(args.seed)
    indices = calibration_rng.choice(len(training[1]), size=512, replace=False)
    calibration = tuple(array[indices] for array in training)

    def after_epoch(epoch):
        budget = cubic_budget(epoch, args.first_prune, args.last_prune, target)
        masked = sum(np.count_nonzero(~weight.mask) for weight in weights)
        if budget > masked:
            if method == "fisher":
                scores = fisher_scores(model, calibration, args.batch_size)
            else:
                scores = tuple(np.abs(weight.data) for weight in weights)
            prune_to_count(weights, scores, budget)
        for weight in weights:
            if np.count_nonzero(weight.data[~weight.mask]):
                raise AssertionError("A masked weight became nonzero.")
        exact_zeros = int(sum(weight.data.size - np.count_nonzero(weight.data) for weight in weights))
        mask_count = int(sum(np.count_nonzero(~weight.mask) for weight in weights))
        if mask_count != budget:
            raise AssertionError("The pruning budget was missed.")
        return {"masked_weights": mask_count, "exact_zero_weights": exact_zeros,
                "sparsity": exact_zeros / total}

    history = fit(model, training, validation, rng, args.epochs, args.batch_size,
                  args.learning_rate, after_epoch=after_epoch)
    test_loss, test_accuracy = evaluate(model, test)
    report_history(history, args.output_dir / method / "learning_curve.csv")
    print(f"{method}: test accuracy {test_accuracy:.2%}, sparsity {history[-1]['sparsity']:.2%}")
    return {
        "test_loss": test_loss,
        "test_accuracy": test_accuracy,
        "total_weights": total,
        "masked_weights": history[-1]["masked_weights"],
        "exact_zero_weights": history[-1]["exact_zero_weights"],
        "sparsity": history[-1]["sparsity"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fashion-mnist-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results/fashion_mnist/part3"))
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--first-prune", type=int, default=3)
    parser.add_argument("--last-prune", type=int, default=15)
    parser.add_argument("--sparsity", type=float, default=0.90)
    args = parser.parse_args()
    if not 0 <= args.sparsity <= 1:
        parser.error("--sparsity must be between 0 and 1.")
    if not 1 <= args.first_prune < args.last_prune < args.epochs:
        parser.error("Use 1 <= first-prune < last-prune < epochs to leave recovery time.")

    results = {method: run(method, args) for method in ("dense", "magnitude", "fisher")}
    dense_accuracy = results["dense"]["test_accuracy"]
    for row in results.values():
        row["accuracy_cost_pp"] = 100 * (dense_accuracy - row["test_accuracy"])
        row["accuracy_retained"] = row["test_accuracy"] / dense_accuracy if dense_accuracy else None
    summary = {"settings": {
        "seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size,
        "learning_rate": args.learning_rate, "first_prune": args.first_prune,
        "last_prune": args.last_prune, "target_sparsity": args.sparsity,
    }, "results": results}
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
