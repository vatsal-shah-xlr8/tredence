"""Compare dense, magnitude, and Fisher pruning on Fashion-MNIST."""

import argparse
import json
from pathlib import Path

import numpy as np

from .datasets import load_fashion_mnist
from ..nn.layers import Linear, fashion_mlp
from ..prune.criteria import fisher_scores
from ..prune.policy import cubic_budget, prune_to_count
from .loop import evaluate, fit, report_history


def train_run(method, args, sparsity):
    # Recreate the Part 2 seed and RNG sequence in every arm.
    rng = np.random.default_rng(args.seed)
    training, validation, test = load_fashion_mnist(args.fashion_mnist_dir, rng)
    model = fashion_mlp(rng)
    weights = tuple(layer.weight for layer in model.layers if isinstance(layer, Linear))
    total = sum(weight.data.size for weight in weights)
    target = int(np.ceil(sparsity * total)) if method != "dense" else 0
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
    return model, test, history


def run(method, args, sparsity, *, history_path=None):
    model, test, history = train_run(method, args, sparsity)
    test_loss, test_accuracy = evaluate(model, test)
    if history_path is not None:
        report_history(history, history_path, title=f"Fashion-MNIST Part 3: {method}")
    print(f"{method}: test accuracy {test_accuracy:.2%}, sparsity {history[-1]['sparsity']:.2%}")
    return {
        "test_loss": test_loss,
        "test_examples": len(test[1]),
        "test_correct": round(test_accuracy * len(test[1])),
        "test_accuracy": test_accuracy,
        "total_weights": sum(layer.weight.data.size for layer in model.layers
                             if isinstance(layer, Linear)),
        "masked_weights": history[-1]["masked_weights"],
        "exact_zero_weights": history[-1]["exact_zero_weights"],
        "sparsity": history[-1]["sparsity"],
    }


def training_parser(description, output_dir, *, seed=7):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--fashion-mnist-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path(output_dir))
    if seed is not None:
        parser.add_argument("--seed", type=int, default=seed)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--first-prune", type=int, default=3)
    parser.add_argument("--last-prune", type=int, default=15)
    return parser


def validate_schedule(parser, args):
    if not 1 <= args.first_prune < args.last_prune < args.epochs:
        parser.error("Use 1 <= first-prune < last-prune < epochs to leave recovery time.")


def main():
    parser = training_parser(__doc__, "results/fashion_mnist/part3")
    parser.add_argument("--sparsity", type=float, default=0.90)
    args = parser.parse_args()
    if not 0 <= args.sparsity <= 1:
        parser.error("--sparsity must be between 0 and 1.")
    validate_schedule(parser, args)

    results = {
        method: run(method, args, args.sparsity,
                    history_path=args.output_dir / method / "learning_curve.csv")
        for method in ("dense", "magnitude", "fisher")
    }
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
