"""Momentum SGD and Adam for mask-aware parameters."""

from dataclasses import dataclass

import numpy as np


@dataclass
class _AdamState:
    first: np.ndarray
    second: np.ndarray
    steps: np.ndarray
    revisions: np.ndarray


class Adam:
    def __init__(self, parameters, learning_rate=0.001, beta1=0.9, beta2=0.999,
                 epsilon=1e-8):
        self.parameters = tuple(parameters)
        if len(set(self.parameters)) != len(self.parameters):
            raise ValueError("Each parameter must appear only once.")
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("Learning rate must be positive and finite.")
        if not (0 <= beta1 < 1 and 0 <= beta2 < 1):
            raise ValueError("Adam betas must be in [0, 1).")
        if not np.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("Epsilon must be positive and finite.")
        self.learning_rate = learning_rate
        self.beta1, self.beta2 = beta1, beta2
        self.epsilon = epsilon
        self._states = [
            _AdamState(np.zeros_like(p.data), np.zeros_like(p.data),
                       np.zeros_like(p.data, dtype=np.int64), p._revisions.copy())
            for p in self.parameters
        ]

    def zero_grad(self):
        for parameter in self.parameters:
            parameter._leaf.grad = None

    def step(self):
        # Prepare every update before committing any. A nonfinite update should
        # leave both weights and moments available for diagnosis.
        updates = []
        for parameter, previous in zip(self.parameters, self._states):
            active = parameter.mask
            reset = ~active | (previous.revisions != parameter._revisions)
            first = np.where(reset, 0, previous.first)
            second = np.where(reset, 0, previous.second)
            steps = np.where(reset, 0, previous.steps)
            state = _AdamState(first, second, steps, parameter._revisions.copy())

            values = None
            if parameter.grad is not None and active.any():
                gradient = parameter.grad[active]
                if not np.isfinite(gradient).all():
                    raise FloatingPointError("Adam received a nonfinite gradient.")
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    first[active] = self.beta1 * first[active] + (1 - self.beta1) * gradient
                    second[active] = self.beta2 * second[active] + (1 - self.beta2) * gradient**2
                    steps[active] += 1
                    # A revived coordinate is on step one even in an old optimizer.
                    m = first[active] / (1 - self.beta1**steps[active])
                    v = second[active] / (1 - self.beta2**steps[active])
                    values = parameter.data.copy()
                    values[active] -= self.learning_rate * m / (np.sqrt(v) + self.epsilon)
                if not np.isfinite(values).all():
                    raise FloatingPointError("Adam produced a nonfinite weight.")
            updates.append((state, values))

        for parameter, (_, values) in zip(self.parameters, updates):
            if values is not None:
                parameter._replace(values)
        self._states = [state for state, _ in updates]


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
