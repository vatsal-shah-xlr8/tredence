"""Shared style for the result charts."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE = "#1765ad"
ORANGE = "#b34a13"
GREEN = "#187758"
INK = "#16283b"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.titlecolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": "#dbe5ee",
})


def save(fig, path):
    fig.savefig(path, dpi=155, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(path)
