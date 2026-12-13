"""Run the Part 2 spiral classification baseline with NumPy only."""

import argparse
import csv
from pathlib import Path

import numpy as np

from .autodiff import Tensor, softmax_cross_entropy
from .layers import spiral_mlp
from .optim import Adam


def make_spirals(points_per_class, rng):
    """Generate balanced, noisy 2D spirals with opposite phases."""
    radii = rng.uniform(0.10, 1.0, (2, points_per_class))
    angles = 2.5 * np.pi * radii + np.array([[0], [np.pi]])
    coordinates = np.stack((radii * np.cos(angles), radii * np.sin(angles)), axis=-1)
    coordinates += rng.normal(0, 0.025, coordinates.shape)
    labels = np.repeat([0, 1], points_per_class)
    return coordinates.reshape(-1, 2), labels


def evaluate(model, dataset):
    features, labels = dataset
    logits = model(Tensor(features))
    loss = float(softmax_cross_entropy(logits, labels).data)
    if not np.isfinite(loss) or not np.isfinite(logits.data).all():
        raise FloatingPointError("Evaluation produced nonfinite logits or loss.")
    accuracy = float(np.mean(logits.data.argmax(axis=1) == labels))
    return loss, accuracy


def train(seed=7, epochs=100, batch_size=64, learning_rate=0.005):
    if epochs <= 0 or batch_size <= 0:
        raise ValueError("Epochs and batch size must be positive.")
    rng = np.random.default_rng(seed)
    features, labels = make_spirals(600, rng)
    validation = make_spirals(150, rng)
    model = spiral_mlp(rng)
    optimizer = Adam(model.parameters(), learning_rate=learning_rate)
    history = []

    # Row zero describes the untrained network.
    for epoch in range(epochs + 1):
        if epoch:
            order = rng.permutation(len(labels))
            for start in range(0, len(order), batch_size):
                batch = order[start:start + batch_size]
                optimizer.zero_grad()
                logits = model(Tensor(features[batch]))
                loss = softmax_cross_entropy(logits, labels[batch])
                if not np.isfinite(loss.data) or not np.isfinite(logits.data).all():
                    raise FloatingPointError(f"Nonfinite logits or loss in epoch {epoch}.")
                loss.backward()
                optimizer.step()

        train_loss, train_accuracy = evaluate(model, (features, labels))
        val_loss, val_accuracy = evaluate(model, validation)
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "validation_loss": val_loss,
            "validation_accuracy": val_accuracy,
        })
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.005)
    parser.add_argument("--output", type=Path, default=Path("results/part2_learning_curve.csv"))
    args = parser.parse_args()
    history = train(args.seed, args.epochs, args.batch_size, args.learning_rate)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=history[0])
        writer.writeheader()
        writer.writerows(history)
    for row in (history[0], history[-1]):
        print(
            f"Epoch {row['epoch']:3d} | "
            f"train {row['train_loss']:.4f} / {row['train_accuracy']:.1%} | "
            f"validation {row['validation_loss']:.4f} / {row['validation_accuracy']:.1%}"
        )
    print(f"Learning curve saved to {args.output}")


if __name__ == "__main__":
    main()
