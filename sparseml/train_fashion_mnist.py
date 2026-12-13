"""Train the Part 2 baseline on local Fashion-MNIST images."""

import argparse
from pathlib import Path

import numpy as np

from .datasets import load_fashion_mnist
from .layers import Linear, ReLU, Sequential
from .training import evaluate, fit, report_history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fashion-mnist-dir", type=Path, required=True,
                        help="Directory containing the four IDX gzip files.")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--output", type=Path,
                        default=Path("results/fashion_mnist/learning_curve.csv"))
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    training, validation, test = load_fashion_mnist(args.fashion_mnist_dir, rng)
    model = Sequential(Linear(784, 64, rng, followed_by_relu=True), ReLU(), Linear(64, 10, rng))
    history = fit(model, training, validation, rng, args.epochs, args.batch_size, args.learning_rate)
    test_loss, test_accuracy = evaluate(model, test)
    print(f"Official test set | loss {test_loss:.4f} | accuracy {test_accuracy:.2%}")
    report_history(history, args.output)


if __name__ == "__main__":
    main()
