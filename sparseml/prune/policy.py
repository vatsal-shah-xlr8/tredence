"""Gradual pruning schedules and exact global weight budgets."""

import numpy as np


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
