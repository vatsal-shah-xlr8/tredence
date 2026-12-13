"""Plot final test accuracy against measured exact-zero sparsity."""

import argparse
import csv
from pathlib import Path

from plot_style import BLUE, GREEN, INK, ORANGE, plt, save


def is_on_frontier(point, points):
    sparsity, accuracy = point
    return not any(
        x >= sparsity and y >= accuracy and (x > sparsity or y > accuracy)
        for x, y in points
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    with args.csv.open(newline="") as file:
        rows = list(csv.DictReader(file))
    points = [(100 * float(row["achieved_sparsity"]), 100 * float(row["test_accuracy"]))
              for row in rows]
    fig, ax = plt.subplots(figsize=(9, 4.9), layout="constrained")
    frontier = sorted({point for point in points if is_on_frontier(point, points)})
    ax.plot(*zip(*frontier), color=GREEN, linewidth=1.5, label="Measured Pareto frontier")
    for method, color, marker in [("dense", INK, "s"), ("magnitude", BLUE, "o"),
                                   ("fisher", ORANGE, "D")]:
        selected = [point for row, point in zip(rows, points) if row["method"] == method]
        if selected:
            ax.scatter(*zip(*selected), color=color, marker=marker, label=method.title(), zorder=3)
    ax.set(title="Fashion-MNIST sparsity vs. accuracy", xlabel="Achieved sparsity (%)",
           ylabel="Official test accuracy (%)", xlim=(-3, 103))
    ax.set_xticks([0, 25, 50, 75, 90, 95, 100])
    ax.grid(alpha=0.8)
    ax.legend(loc="lower left")
    save(fig, args.csv.with_suffix(".png"))


if __name__ == "__main__":
    main()
