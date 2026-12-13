"""Train the default Part 2 baseline on synthetic spirals."""

import argparse
from pathlib import Path

import numpy as np

from ..nn.layers import spiral_mlp
from .loop import fit, report_history


def make_spirals(points_per_class, rng):
    """Generate balanced, noisy 2D spirals with opposite phases."""
    radii = rng.uniform(0.10, 1.0, (2, points_per_class))
    angles = 2.5 * np.pi * radii + np.array([[0], [np.pi]])
    coordinates = np.stack((radii * np.cos(angles), radii * np.sin(angles)), axis=-1)
    coordinates += rng.normal(0, 0.025, coordinates.shape)
    labels = np.repeat([0, 1], points_per_class)
    return coordinates.reshape(-1, 2), labels


def train(seed=7, epochs=100, batch_size=64, learning_rate=0.005):
    rng = np.random.default_rng(seed)
    features, labels = make_spirals(600, rng)
    validation = make_spirals(150, rng)
    model = spiral_mlp(rng)
    return fit(model, (features, labels), validation, rng, epochs, batch_size, learning_rate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.005)
    parser.add_argument("--output", type=Path, default=Path("results/spiral/learning_curve.csv"))
    args = parser.parse_args()

    history = train(args.seed, args.epochs, args.batch_size, args.learning_rate)
    report_history(history, args.output, title="Spiral classification")


if __name__ == "__main__":
    main()
