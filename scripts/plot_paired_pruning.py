"""Plot per-seed accuracy differences and the paired bootstrap interval."""

import argparse
import csv
import json
from pathlib import Path

from plot_style import BLUE, GREEN, INK, ORANGE, plt, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    with args.csv.open(newline="") as file:
        rows = list(csv.DictReader(file))
    summary = json.loads(args.csv.with_name("summary.json").read_text())["comparison"]
    differences = [float(row["fisher_minus_magnitude_pp"]) for row in rows]
    mean = summary["mean_difference_pp"]
    low, high = summary["difference_95pct_bootstrap_ci_pp"]
    margin = summary["material_gain_pp"]
    positions = list(range(len(rows)))
    mean_position = len(rows) + 0.5
    fig, ax = plt.subplots(figsize=(8.5, 5.7), layout="constrained")
    ax.axvline(0, color=INK, linewidth=1)
    ax.axvline(margin, color=GREEN, linestyle="--", label=f"Material gain (+{margin:.2f} pp)")
    ax.scatter(differences, positions, color=[ORANGE if value < 0 else BLUE for value in differences])
    ax.errorbar(mean, mean_position, xerr=[[mean-low], [high-mean]], fmt="D", color=INK, capsize=4)
    ax.set_yticks(positions + [mean_position], [f"Seed {row['seed']}" for row in rows] + ["Mean and 95% CI"])
    ax.set(title="Fashion-MNIST: Fisher vs. magnitude at 90% sparsity",
           xlabel="Fisher minus magnitude (percentage points)")
    ax.grid(axis="x")
    ax.invert_yaxis()
    ax.legend(loc="upper right")
    save(fig, args.csv.with_suffix(".png"))


if __name__ == "__main__":
    main()
