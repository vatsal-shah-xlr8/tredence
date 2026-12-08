"""Parameter masks, global magnitude pruning, and momentum SGD."""

import numpy as np

from .autodiff import Tensor


class Parameter:
    """Owns a trainable leaf and a mask for its current training step."""

    def __init__(self, values):
        self._leaf = Tensor(values, requires_grad=True)
        self._mask = np.ones(self._leaf.data.shape, dtype=bool)
        self._mask.setflags(write=False)
        self._revisions = np.zeros(self._mask.shape, dtype=np.int64)

    @property
    def data(self):
        return self._leaf.data

    @property
    def grad(self):
        return self._leaf.grad

    @property
    def mask(self):
        return self._mask.view()

    def tensor(self):
        """Apply the mask in both directions. Masked derivatives are zero."""
        leaf, mask = self._leaf, self._mask
        return Tensor._result(
            np.where(mask, leaf.data, 0), (leaf,), lambda g: (np.where(mask, g, 0),)
        )

    def set_mask(self, mask):
        """Change connectivity between steps. Newly active values start at zero."""
        mask = np.array(mask, dtype=bool, copy=True)
        if mask.shape != self._mask.shape:
            raise ValueError("Mask shape must match parameter shape.")
        changed = mask != self._mask
        if not changed.any():
            return
        self._revisions[changed] += 1
        mask.setflags(write=False)
        self._mask = mask
        self._replace(np.where(mask, self.data, 0))

    def _replace(self, values):
        # An old graph can still backpropagate into its old leaf without
        # modifying gradients on the current leaf.
        self._leaf = Tensor(values, requires_grad=True)


class SGD:
    """Momentum SGD with independent velocity for each parameter coordinate."""

    def __init__(self, parameters, learning_rate=0.1, momentum=0.9):
        self.parameters = tuple(parameters)
        if len(set(self.parameters)) != len(self.parameters):
            raise ValueError("Each parameter must appear only once.")
        if not np.isfinite(learning_rate) or learning_rate <= 0 or not 0 <= momentum < 1:
            raise ValueError("Use a positive finite learning rate and momentum in [0, 1).")
        self.learning_rate = learning_rate
        self.momentum = momentum
        self._velocities = [np.zeros_like(p.data) for p in self.parameters]
        self._revisions = [p._revisions.copy() for p in self.parameters]

    def zero_grad(self):
        for parameter in self.parameters:
            parameter._leaf.grad = None

    def step(self):
        for parameter, velocity, revisions in zip(
            self.parameters, self._velocities, self._revisions
        ):
            mask = parameter.mask
            velocity[(revisions != parameter._revisions) | ~mask] = 0
            revisions[...] = parameter._revisions
            if parameter.grad is None:
                continue
            velocity[mask] = self.momentum * velocity[mask] + parameter.grad[mask]
            parameter._replace(np.where(mask, parameter.data - self.learning_rate * velocity, 0))


def prune_to_sparsity(parameters, sparsity):
    """Remove the smallest active magnitudes to reach floor(sparsity * total)."""
    if not 0 <= sparsity <= 1:
        raise ValueError("Sparsity must be in [0, 1].")
    parameters = tuple(parameters)
    if not parameters:
        return
    if len(set(parameters)) != len(parameters):
        raise ValueError("Each parameter must appear only once.")
    masks = np.concatenate([p.mask.ravel() for p in parameters])
    count = int(sparsity * masks.size) - np.count_nonzero(~masks)
    if count <= 0:
        return
    active = np.flatnonzero(masks)
    magnitudes = np.concatenate([np.abs(p.data).ravel() for p in parameters])
    order = np.argsort(magnitudes[active], kind="stable")
    masks[active[order[:count]]] = False

    offset = 0
    for parameter in parameters:
        size = parameter.data.size
        parameter.set_mask(masks[offset:offset + size].reshape(parameter.data.shape))
        offset += size
