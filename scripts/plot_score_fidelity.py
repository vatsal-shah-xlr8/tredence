"""Plot rank correlation with measured single-weight removal losses."""

import argparse
import json
from pathlib import Path

from plot_style import BLUE, ORANGE, plt, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    args = parser.parse_args()
    groups = json.loads(args.summary.read_text())["correlations"]
    positions = range(len(groups))
    fig, ax = plt.subplots(figsize=(8, 4.4), layout="constrained")
    for method, color, offset in [("magnitude", BLUE, -0.18), ("fisher", ORANGE, 0.18)]:
        bars = ax.bar([x + offset for x in positions],
                      [values[f"{method}_spearman"] for values in groups.values()],
                      width=0.36, label=method.title(), color=color)
        ax.bar_label(bars, fmt="%.3f", padding=4)
    ax.axhline(0, color="#16283b", linewidth=0.8)
    ax.set(title="How well do pruning scores rank single-weight loss changes?",
           ylabel="Spearman rank correlation", ylim=(-1, 1))
    ax.set_xticks(positions, ["Hidden layer", "Output layer", "Pooled (equal per layer)"])
    ax.grid(axis="y", alpha=0.65)
    ax.legend(loc="lower right")
    save(fig, args.summary.with_name("single_removals.png"))


if __name__ == "__main__":
    main()
