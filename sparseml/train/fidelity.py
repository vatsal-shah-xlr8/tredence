"""Compare pruning scores against actual single-weight removal losses."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ..nn.layers import Linear, fashion_mlp
from ..prune.criteria import fisher_scores
from .datasets import load_fashion_mnist
from .loop import evaluate, fit
from .reporting import draw_chart


def ranks(values):
    """Average the ranks of tied values."""
    _, groups, counts = np.unique(values, return_inverse=True, return_counts=True)
    midpoints = counts.cumsum() - (counts - 1) / 2
    return midpoints[groups]


def rank_correlation(predictions, actual):
    predicted_ranks, actual_ranks = ranks(predictions), ranks(actual)
    if np.ptp(predicted_ranks) == 0 or np.ptp(actual_ranks) == 0:
        return None
    return float(np.corrcoef(predicted_ranks, actual_ranks)[0, 1])


def run(data_dir, output):
    seed, epochs, batch_size, learning_rate = 7, 3, 128, 0.001
    rng = np.random.default_rng(seed)
    training, validation, _ = load_fashion_mnist(data_dir, rng)
    model = fashion_mlp(rng)
    fit(model, training, validation, rng, epochs, batch_size, learning_rate)

    # Match the pruning run's training-only calibration draw. Evaluate on
    # the separate validation split so the score never sees these labels.
    calibration_indices = np.random.default_rng(seed).choice(len(training[1]), 512, replace=False)
    calibration = tuple(array[calibration_indices] for array in training)
    scores = fisher_scores(model, calibration, batch_size)
    baseline, _ = evaluate(model, validation)
    candidates = np.random.default_rng(27)
    rows = []
    layers = [layer for layer in model.layers if isinstance(layer, Linear)]
    for name, layer, layer_scores in zip(("hidden", "output"), layers, scores):
        param = layer.weight
        original_mask = param.mask.copy()
        original_weights = param.data.copy()
        # Sample equally per layer to include enough of the smaller output layer.
        indices = candidates.choice(original_weights.size, 128, replace=False)
        for flat_index in indices:
            index = np.unravel_index(flat_index, original_weights.shape)
            mask = original_mask.copy()
            mask[index] = False
            try:
                param.set_mask(mask)
                ablated, _ = evaluate(model, validation)
            finally:
                param.set_mask(original_mask)
                # Revival starts at zero, so restore the exact checkpoint value.
                param._replace(original_weights)
            rows.append({
                "layer": name, "input_index": int(index[0]), "output_index": int(index[1]),
                "weight": float(original_weights[index]),
                "magnitude_score": float(abs(original_weights[index])),
                "fisher_score": float(layer_scores[index]),
                "loss_after_removal": ablated, "loss_delta": ablated - baseline,
            })

    correlations = {}
    for group in ("hidden", "output", "pooled_equal_per_layer"):
        selected = [row for row in rows if group == "pooled_equal_per_layer" or row["layer"] == group]
        actual = [row["loss_delta"] for row in selected]
        correlations[group] = {
            "connections": len(selected),
            "magnitude_spearman": rank_correlation([row["magnitude_score"] for row in selected], actual),
            "fisher_spearman": rank_correlation([row["fisher_score"] for row in selected], actual),
        }

    output.mkdir(parents=True, exist_ok=True)
    with (output / "single_removals.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "seed": seed, "checkpoint_epoch": epochs, "batch_size": batch_size,
        "learning_rate": learning_rate, "candidate_seed": 27,
        "calibration_examples": len(calibration_indices), "evaluation_examples": len(validation[1]),
        "baseline_validation_loss": baseline, "correlations": correlations,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    draw_chart("score_fidelity", output / "summary.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fashion-mnist-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results/fashion_mnist/score_fidelity"))
    args = parser.parse_args()
    run(args.fashion_mnist_dir, args.output_dir)


if __name__ == "__main__":
    main()
