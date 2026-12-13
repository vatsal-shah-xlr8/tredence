"""Training and metrics shared by the dataset entry points."""

import csv

import numpy as np

from ..engine.autodiff import Tensor, softmax_cross_entropy
from ..nn.optim import Adam
from .reporting import draw_chart


def evaluate(model, dataset):
    features, labels = dataset
    logits = model(Tensor(features))
    loss = float(softmax_cross_entropy(logits, labels).data)
    if not np.isfinite(loss) or not np.isfinite(logits.data).all():
        raise FloatingPointError("Evaluation produced nonfinite logits or loss.")
    accuracy = float(np.mean(logits.data.argmax(axis=1) == labels))
    return loss, accuracy


def fit(model, training, validation, rng, epochs, batch_size, learning_rate, *, after_epoch=None):
    if epochs <= 0 or batch_size <= 0:
        raise ValueError("Epochs and batch size must be positive.")
    features, labels = training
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

        extra_metrics = after_epoch(epoch) if after_epoch is not None else {}
        train_loss, train_accuracy = evaluate(model, training)
        val_loss, val_accuracy = evaluate(model, validation)
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "validation_loss": val_loss,
            "validation_accuracy": val_accuracy,
            **extra_metrics,
        })
    return history


def report_history(history, output, *, title):
    """Write the metrics and generate the companion learning curve chart."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=history[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(history)
    for row in (history[0], history[-1]):
        print(
            f"Epoch {row['epoch']:3d} | "
            f"train {row['train_loss']:.4f} / {row['train_accuracy']:.1%} | "
            f"validation {row['validation_loss']:.4f} / {row['validation_accuracy']:.1%}"
        )
    print(f"Learning curve saved to {output}", flush=True)
    draw_chart("learning_curve", output, "--title", title)
