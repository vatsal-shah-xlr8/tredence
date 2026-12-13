"""Compare measured arithmetic, array storage, and inference latency."""

import argparse
import csv
from pathlib import Path

from plot_style import BLUE, ORANGE, plt, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    with args.csv.open(newline="") as file:
        rows = {(row["path"], int(row["batch_size"])): row for row in csv.DictReader(file)}
    panels = (
        ("Weight multiplications per image", "weight_multiplications_per_image", 1, ",.0f"),
        ("Inference array payload (bytes)", "array_payload_bytes", 1, ",.0f"),
        ("Median latency, batch of 1 (µs)", "median_microseconds_per_batch", 1, ".2f"),
        ("Median latency, batch of 128 (µs)", "median_microseconds_per_batch", 128, ".2f"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(10, 5), layout="constrained")
    fig.suptitle("Fashion-MNIST inference cost at 90% sparsity", fontsize=16, fontweight="bold")
    for ax, (title, field, batch, fmt) in zip(axes.flat, panels):
        values = [float(rows[path, batch][field]) for path in ("dense_zero_filled", "sparse")]
        bars = ax.barh(["Dense, zero-filled", "Sparse"], values, color=[BLUE, ORANGE])
        ax.bar_label(bars, labels=[format(value, fmt) for value in values], padding=4)
        ax.set(title=title, xlim=(0, max(values) * 1.26))
        ax.invert_yaxis()
        ax.tick_params(axis="x", bottom=False, labelbottom=False)
        ax.spines["bottom"].set_visible(False)
    save(fig, args.csv.with_suffix(".png"))


if __name__ == "__main__":
    main()
