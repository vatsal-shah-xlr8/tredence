"""Composable layers built from the Part 1 tensor operations."""

import numpy as np

from ..engine.parameter import Parameter


class Linear:
    def __init__(self, inputs, outputs, rng, *, followed_by_relu=False):
        variance = (2 if followed_by_relu else 1) / inputs
        self.weight = Parameter(rng.normal(0, np.sqrt(variance), (inputs, outputs)))
        self.bias = Parameter(np.zeros(outputs))

    def __call__(self, x):
        return x @ self.weight.tensor() + self.bias.tensor()

    def parameters(self):
        return (self.weight, self.bias)


class ReLU:
    def __call__(self, x):
        return x.relu()

    def parameters(self):
        return ()


class Sequential:
    def __init__(self, *layers):
        self.layers = layers

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        return tuple(parameter for layer in self.layers for parameter in layer.parameters())


def spiral_mlp(rng):
    """Two coordinates in, two class logits out."""
    return Sequential(
        Linear(2, 32, rng, followed_by_relu=True),
        ReLU(),
        Linear(32, 32, rng, followed_by_relu=True),
        ReLU(),
        Linear(32, 2, rng),
    )


def fashion_mlp(rng):
    """The shared dense and pruned Fashion-MNIST architecture."""
    return Sequential(
        Linear(784, 64, rng, followed_by_relu=True),
        ReLU(),
        Linear(64, 10, rng),
    )
