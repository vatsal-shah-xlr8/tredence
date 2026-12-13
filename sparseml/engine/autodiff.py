"""A small reverse-mode autodiff engine for real NumPy arrays."""

from numbers import Integral

import numpy as np


def _unbroadcast(gradient, shape):
    """Sum the contributions from every copy made by broadcasting."""
    while gradient.ndim > len(shape):
        gradient = gradient.sum(axis=0)
    for axis, size in enumerate(shape):
        if size == 1:
            gradient = gradient.sum(axis=axis, keepdims=True)
    return gradient


class Tensor:
    """A value and the local derivatives that connect it to its parents."""

    __array_priority__ = 1000

    def __init__(self, data, requires_grad=False, *, _parents=(), _vjp=None):
        self._data = np.array(data, dtype=np.float64, copy=True)
        self._data.setflags(write=False)
        self.requires_grad = requires_grad
        self.grad = None
        self._parents = _parents
        self._vjp = _vjp

    @property
    def data(self):
        return self._data.view()

    @staticmethod
    def _as_tensor(value):
        return value if isinstance(value, Tensor) else Tensor(value)

    @classmethod
    def _result(cls, data, parents, vjp):
        if any(parent.requires_grad for parent in parents):
            return cls(data, True, _parents=parents, _vjp=vjp)
        return cls(data)

    def backward(self, gradient=None):
        """Accumulate gradients. Non-scalar outputs require an explicit seed."""
        if not self.requires_grad:
            raise ValueError("This tensor does not track gradients.")
        if gradient is None:
            if self._data.ndim != 0:
                raise ValueError("Provide a gradient for a non-scalar output.")
            gradient = np.ones_like(self._data)
        else:
            gradient = np.asarray(gradient, dtype=np.float64)
            if gradient.shape != self._data.shape:
                raise ValueError("Gradient shape must match output shape.")

        # An explicit stack avoids recursion limits on long computations.
        order, visited = [], set()
        stack = [(self, False)]
        while stack:
            node, expanded = stack.pop()
            if expanded:
                order.append(node)
            elif node not in visited:
                visited.add(node)
                stack.append((node, True))
                stack.extend((p, False) for p in node._parents if p.requires_grad)

        # Use fresh adjoints on every call. Stored gradients are for callers.
        adjoints = {self: gradient}
        for node in reversed(order):
            incoming = adjoints[node]
            node.grad = incoming.copy() if node.grad is None else node.grad + incoming
            if node._vjp is None:
                continue
            for parent, contribution in zip(node._parents, node._vjp(incoming)):
                if parent.requires_grad:
                    contribution = _unbroadcast(contribution, parent._data.shape)
                    if parent in adjoints:
                        adjoints[parent] = adjoints[parent] + contribution
                    else:
                        adjoints[parent] = contribution

    def _binary(self, other, forward, vjp):
        other = self._as_tensor(other)
        left, right = self._data, other._data
        return self._result(
            forward(left, right), (self, other), lambda g: vjp(g, left, right)
        )

    def __add__(self, other):
        return self._binary(other, np.add, lambda g, a, b: (g, g))

    def __sub__(self, other):
        return self._binary(other, np.subtract, lambda g, a, b: (g, -g))

    def __mul__(self, other):
        return self._binary(other, np.multiply, lambda g, a, b: (g * b, g * a))

    def __truediv__(self, other):
        return self._binary(other, np.divide, lambda g, a, b: (g / b, -g * (a / b) / b))

    __radd__ = __add__
    __rmul__ = __mul__

    def __rsub__(self, other):
        return self._as_tensor(other) - self

    def __rtruediv__(self, other):
        return self._as_tensor(other) / self

    def __matmul__(self, other):
        other = self._as_tensor(other)
        left, right = self._data, other._data
        result = left @ right
        left_vector, right_vector = left.ndim == 1, right.ndim == 1
        left_matrix = left[None, :] if left_vector else left
        right_matrix = right[:, None] if right_vector else right

        def vjp(gradient):
            if right_vector:
                gradient = np.expand_dims(gradient, -1)
            if left_vector:
                gradient = np.expand_dims(gradient, -2)
            dleft = gradient @ right_matrix.swapaxes(-2, -1)
            dright = left_matrix.swapaxes(-2, -1) @ gradient
            if left_vector:
                dleft = dleft.squeeze(-2)
            if right_vector:
                dright = dright.squeeze(-1)
            return dleft, dright

        return self._result(result, (self, other), vjp)

    def __rmatmul__(self, other):
        return self._as_tensor(other) @ self

    def _reduce(self, reducer, axis, keepdims):
        data = reducer(self._data, axis=axis, keepdims=keepdims)
        axes = (axis,) if isinstance(axis, Integral) else axis
        scale = 1
        if reducer is np.mean and self._data.ndim:
            scale = self._data.size if axes is None else np.prod(
                [self._data.shape[i] for i in axes], dtype=int
            )

        def vjp(gradient):
            if axes is not None and not keepdims and self._data.ndim:
                gradient = np.expand_dims(gradient, axes)
            return (np.broadcast_to(gradient, self._data.shape) / scale,)

        return self._result(data, (self,), vjp)

    def sum(self, axis=None, keepdims=False):
        return self._reduce(np.sum, axis, keepdims)

    def mean(self, axis=None, keepdims=False):
        return self._reduce(np.mean, axis, keepdims)

    def relu(self):
        return self._result(
            np.maximum(self._data, 0), (self,), lambda g: (g * (self._data > 0),)
        )

    def tanh(self):
        value = np.tanh(self._data)
        return self._result(value, (self,), lambda g: (g * (1 - value**2),))


def softmax_cross_entropy(logits, labels):
    """Mean cross-entropy for (batch, classes) logits and integer class IDs."""
    scores = logits.data
    labels = np.asarray(labels)
    if scores.ndim != 2 or min(scores.shape) == 0:
        raise ValueError("Logits must have a nonempty (batch, classes) shape.")
    batch, classes = scores.shape
    if labels.shape != (batch,) or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("Provide one integer class ID per example.")
    if np.any((labels < 0) | (labels >= classes)):
        raise ValueError("Class IDs are out of range.")

    rows = np.arange(batch)
    shifted = scores - scores.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    normalizers = exponentials.sum(axis=1, keepdims=True)
    loss = (np.log(normalizers[:, 0]) - shifted[rows, labels]).mean()
    derivative = exponentials / normalizers
    derivative[rows, labels] -= 1
    derivative /= batch
    return Tensor._result(loss, (logits,), lambda g: (g * derivative,))
