"""Empirical Fisher scores and exact global pruning budgets."""

import numpy as np

from .autodiff import Tensor, softmax_cross_entropy
from .layers import Linear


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


def cubic_budget(epoch, first, last, final_count):
    """Return how many connections should be removed after this epoch."""
    if epoch < first:
        return 0
    if epoch >= last:
        return final_count
    progress = (epoch - first + 1) / (last - first + 1)
    return int(final_count * (1 - (1 - progress)**3))


def prune_to_count(weights, scores, target_count):
    """Remove the lowest scores globally. Existing masks are monotonic."""
    masks = np.concatenate([p.mask.ravel() for p in weights])
    if not 0 <= target_count <= masks.size:
        raise ValueError("Pruning count must be between zero and the total weight count.")
    if len(scores) != len(weights) or any(s.shape != p.data.shape for p, s in zip(weights, scores)):
        raise ValueError("Provide one score per weight.")
    remove = target_count - np.count_nonzero(~masks)
    if remove <= 0:
        return

    active = np.flatnonzero(masks)
    active_scores = np.concatenate([s.ravel() for s in scores])[active]
    if not np.isfinite(active_scores).all():
        raise FloatingPointError("Nonfinite pruning score.")
    order = np.argsort(active_scores, kind="stable")
    masks[active[order[:remove]]] = False

    offset = 0
    for parameter in weights:
        size = parameter.data.size
        parameter.set_mask(masks[offset:offset + size].reshape(parameter.data.shape))
        offset += size
