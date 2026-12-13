"""Empirical Fisher scores for pruning."""

import numpy as np

from ..engine.autodiff import Tensor, softmax_cross_entropy
from ..nn.layers import Linear


def linear_fisher(inputs, mean_loss_gradient):
    """Mean squared per-example weight gradient for one linear layer."""
    batch_size = len(inputs)
    # The mean loss already divided each example's output gradient by B.
    output_gradient = batch_size * mean_loss_gradient
    return (inputs**2).T @ (output_gradient**2) / batch_size


def empirical_fisher(model, calibration, batch_size):
    """Measure the current network using a fixed set of training examples."""
    features, labels = calibration
    if not len(labels) or batch_size <= 0:
        raise ValueError("Use a nonempty calibration set and positive batch size.")
    weights = [layer.weight for layer in model.layers if isinstance(layer, Linear)]
    totals = [np.zeros_like(weight.data) for weight in weights]
    # Parameter leaves also receive gradients during calibration. The caller
    # runs this between epochs, and we clear those gradients before returning.
    for parameter in model.parameters():
        parameter._leaf.grad = None
    try:
        for start in range(0, len(labels), batch_size):
            batch = slice(start, start + batch_size)
            x = Tensor(features[batch])
            trace = []
            for layer in model.layers:
                output = layer(x)
                if isinstance(layer, Linear):
                    trace.append((x.data, output))
                x = output
            loss = softmax_cross_entropy(x, labels[batch])
            if not np.isfinite(loss.data):
                raise FloatingPointError("Nonfinite calibration loss.")
            loss.backward()
            for total, (inputs, output) in zip(totals, trace):
                total += len(inputs) * linear_fisher(inputs, output.grad)
    finally:
        for parameter in model.parameters():
            parameter._leaf.grad = None
    return tuple(total / len(labels) for total in totals)


def fisher_scores(model, calibration, batch_size):
    """Approximate the local removal cost as 0.5 * E[gradient**2] * weight**2."""
    fisher = empirical_fisher(model, calibration, batch_size)
    weights = (layer.weight for layer in model.layers if isinstance(layer, Linear))
    return tuple(0.5 * diagonal * weight.data**2 for diagonal, weight in zip(fisher, weights))
