"""Plot loss, accuracy, and available sparsity from a run's CSV."""

import argparse
import csv
from pathlib import Path

from plot_style import BLUE, GREEN, ORANGE, plt, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--title", required=True)
    args = parser.parse_args()
    with args.csv.open(newline="") as file:
        rows = [{key: float(value) for key, value in row.items()} for row in csv.DictReader(file)]
    epochs = [row["epoch"] for row in rows]
    metrics = [("loss", "Cross-entropy loss", 1), ("accuracy", "Accuracy (%)", 100)]
    has_sparsity = "sparsity" in rows[0]
    fig, axes = plt.subplots(1, 3 if has_sparsity else 2, figsize=(12 if has_sparsity else 9, 3.9),
                             layout="constrained")
    fig.suptitle(args.title, fontsize=16, fontweight="bold")
    for ax, (key, label, scale) in zip(axes, metrics):
        values = []
        for split, color, style in [("train", BLUE, "-"), ("validation", ORANGE, "--")]:
            series = [row[f"{split}_{key}"] * scale for row in rows]
            values.extend(series)
            ax.plot(epochs, series, style, color=color, label=split.replace("train", "training").title())
        if key == "loss" and min(values) > 0 and max(values) / min(values) >= 100:
            ax.set_yscale("log")
            label += " (log scale)"
        ax.set_title(label)
    if has_sparsity:
        axes[-1].plot(epochs, [100 * row["sparsity"] for row in rows], color=GREEN)
        axes[-1].set(title="Exact-zero weights (%)", ylim=(-3, 103))
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(axis="y")
    axes[0].legend()
    save(fig, args.csv.with_suffix(".png"))


if __name__ == "__main__":
    main()
