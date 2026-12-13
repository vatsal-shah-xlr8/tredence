"""Draw loss, accuracy, and available sparsity from a run's CSV using Pillow."""

import argparse
import csv
from math import ceil, floor, isfinite, log10
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


INK = "#17283c"
MUTED = "#4b5e74"
GRID = "#dbe5ee"
BLUE = "#1765ad"
ORANGE = "#b34a13"
GREEN = "#187758"
PANEL_WIDTH = 490


def draw_chart(rows, title, destination):
    has_sparsity = "sparsity" in rows[0]
    panel_count = 3 if has_sparsity else 2
    width = 100 + panel_count * PANEL_WIDTH
    image = Image.new("RGB", (width, 545), "white")
    canvas = ImageDraw.Draw(image)

    def label(x, y, value, size=17, anchor="la", color=INK):
        canvas.text((x, y), value, font=ImageFont.load_default(size=size),
                    fill=color, anchor=anchor)

    def line(points, color, thickness=2):
        canvas.line(points, fill=color, width=thickness, joint="curve")

    label(37, 26, title, size=31)
    label(38, 71, "One measurement per epoch", color=MUTED)
    epochs = [row["epoch"] for row in rows]
    last = max(epochs)
    tick_step = max(1, ceil(last / 5))
    epoch_ticks = sorted(set(range(0, int(last), tick_step)) | {int(last)})

    def panel(column, heading, series, ticks, limits, transform=float):
        left = 82 + PANEL_WIDTH * column
        right, top, bottom = left + 395, 136, 425
        low, high = limits

        def x(epoch):
            return left + (right - left) * epoch / max(1, last)

        def y(value):
            return bottom - (bottom - top) * (transform(value) - low) / (high - low)

        label(left, 105, heading, size=22)
        for value, text in ticks:
            pos = y(value)
            line([(left, pos), (right, pos)], GRID)
            label(left - 10, pos, text, size=15, anchor="rm", color=MUTED)
        for epoch in epoch_ticks:
            label(x(epoch), bottom + 11, str(epoch), size=15, anchor="ma", color=MUTED)
        label((left + right) / 2, bottom + 40, "Epoch", anchor="ma")
        for key, color, markers in series:
            points = [(x(row["epoch"]), y(row[key])) for row in rows]
            line(points, color, thickness=3)
            if markers:
                for px, py in points[::max(1, len(points) // 12)]:
                    canvas.ellipse((px - 3, py - 3, px + 3, py + 3), fill=color)

    loss = [("train_loss", BLUE, False), ("validation_loss", ORANGE, True)]
    losses = [row[key] for row in rows for key, _, _ in loss]
    if min(losses) > 0 and max(losses) / min(losses) >= 100:
        low = floor(log10(min(losses)))
        high = ceil(log10(max(losses)))
        ticks = [(10.0**power, f"{10.0**power:g}") for power in range(low, high + 1)]
        panel(0, "Cross-entropy loss (log scale)", loss, ticks, (low, high), log10)
    else:
        step = 0.5 if max(losses) <= 3 else max(1, ceil(max(losses) / 5))
        levels = ceil(max(losses) / step) or 1
        ticks = [(i * step, f"{i * step:g}") for i in range(levels + 1)]
        panel(0, "Cross-entropy loss", loss, ticks, (0, levels * step))

    percentages = [(i / 100, f"{i}%") for i in range(0, 101, 20)]
    panel(1, "Accuracy", [("train_accuracy", BLUE, False),
                           ("validation_accuracy", ORANGE, True)], percentages, (0, 1.03))
    if has_sparsity:
        panel(2, "Exact-zero weights", [("sparsity", GREEN, False)], percentages, (0, 1.03))

    for x, name, color in [(width / 2 - 150, "Training", BLUE),
                           (width / 2 + 20, "Validation", ORANGE)]:
        line([(x, 512), (x + 25, 512)], color, thickness=3)
        if color == ORANGE:
            canvas.ellipse((x + 9, 509, x + 15, 515), fill=color)
        label(x + 33, 512, name, anchor="lm")
    image.save(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--title", required=True)
    args = parser.parse_args()
    with args.csv.open(newline="") as file:
        rows = [{key: float(value) for key, value in row.items()} for row in csv.DictReader(file)]
    if not rows or not all(isfinite(value) for row in rows for value in row.values()):
        parser.error("The CSV must contain finite epoch metrics.")
    destination = args.csv.with_suffix(".png")
    draw_chart(rows, args.title, destination)
    print(destination)


if __name__ == "__main__":
    main()
