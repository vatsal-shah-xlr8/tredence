"""Compare magnitude and Fisher pruning using paired Fashion-MNIST seeds."""

import argparse
import csv
from itertools import product
import json

import numpy as np

from .pruned_fashion_mnist import run, training_parser, validate_schedule

SEEDS = tuple(range(10, 20))
TARGET = 0.90
MATERIAL_GAIN_PP = 0.50
BOOTSTRAP_REPLICATES = 50_000
BOOTSTRAP_SEED = 2026
from .reporting import draw_chart


def compare(rows):
    magnitude = 100 * np.array([row["magnitude_test_accuracy"] for row in rows])
    fisher = 100 * np.array([row["fisher_test_accuracy"] for row in rows])
    differences = fisher - magnitude
    mean = float(differences.mean())
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    indices = rng.integers(len(rows), size=(BOOTSTRAP_REPLICATES, len(rows)))
    resampled_means = differences[indices].mean(axis=1)
    upper = float(np.quantile(resampled_means, 0.95))

    # Enumerate all sign assignments of the observed paired differences.
    # Use integer test-correct counts so opposite signs tie exactly.
    correct_differences = np.array([row["fisher_test_correct"] - row["magnitude_test_correct"]
                                    for row in rows])
    signs = np.array(list(product((-1, 1), repeat=len(rows))))
    null_sums = signs @ correct_differences
    p_value = float(np.mean(np.abs(null_sums) >= abs(correct_differences.sum())))
    return {
        "magnitude_mean_accuracy_pct": float(magnitude.mean()),
        "magnitude_sample_sd_pp": float(magnitude.std(ddof=1)),
        "fisher_mean_accuracy_pct": float(fisher.mean()),
        "fisher_sample_sd_pp": float(fisher.std(ddof=1)),
        "mean_difference_pp": mean,
        "difference_sample_sd_pp": float(differences.std(ddof=1)),
        "difference_95pct_bootstrap_ci_pp": np.quantile(resampled_means, [0.025, 0.975]).tolist(),
        "difference_one_sided_95pct_upper_pp": upper,
        "exact_two_sided_sign_flip_p": p_value,
        "fisher_wins": int(np.count_nonzero(correct_differences > 0)),
        "ties": int(np.count_nonzero(correct_differences == 0)),
        "material_gain_pp": MATERIAL_GAIN_PP,
        "claim_supported": upper < MATERIAL_GAIN_PP,
    }


def main():
    parser = training_parser(__doc__, "results/fashion_mnist/baseline_comparison", seed=None)
    args = parser.parse_args()
    validate_schedule(parser, args)
    rows = []
    for seed in SEEDS:
        print(f"Paired seed {seed}")
        settings = argparse.Namespace(**(vars(args) | {"seed": seed}))
        magnitude = run("magnitude", settings, TARGET)
        fisher = run("fisher", settings, TARGET)
        zeros = magnitude["exact_zero_weights"]
        if zeros != fisher["exact_zero_weights"]:
            raise AssertionError("Compared models must have the same exact-zero count.")
        magnitude_correct = magnitude["test_correct"]
        fisher_correct = fisher["test_correct"]
        if magnitude["test_examples"] != fisher["test_examples"]:
            raise AssertionError("Compared models must use the same test set size.")
        examples = magnitude["test_examples"]
        rows.append({
            "seed": seed,
            "target_sparsity": TARGET,
            "achieved_sparsity": magnitude["sparsity"],
            "total_weights": magnitude["total_weights"],
            "exact_zero_weights": zeros,
            "test_examples": examples,
            "magnitude_test_correct": magnitude_correct,
            "magnitude_test_accuracy": magnitude["test_accuracy"],
            "fisher_test_correct": fisher_correct,
            "fisher_test_accuracy": fisher["test_accuracy"],
            "fisher_minus_magnitude_pp": 100 * (fisher_correct - magnitude_correct) / examples,
        })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "paired_accuracy.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "settings": {
            "seeds": SEEDS, "target_sparsity": TARGET, "epochs": args.epochs,
            "batch_size": args.batch_size, "learning_rate": args.learning_rate,
            "first_prune": args.first_prune, "last_prune": args.last_prune,
            "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        },
        "comparison": compare(rows),
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["comparison"], indent=2), flush=True)
    draw_chart("paired_pruning", args.output_dir / "paired_accuracy.csv")


if __name__ == "__main__":
    main()
