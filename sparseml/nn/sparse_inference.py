"""Inference with compressed rows of the transposed weight matrix."""

import numpy as np


class SparseLinear:
    """Store just the nonzeros, grouped by output neuron."""

    def __init__(self, weight, bias):
        self.input_size = weight.shape[0]
        self.bias = np.array(bias, copy=True)
        rows, columns = np.nonzero(weight.T)
        self.values = weight.T[rows, columns]
        self.input_indices = columns
        counts = np.bincount(rows, minlength=len(self.bias))
        self.row_offsets = np.concatenate(([0], np.cumsum(counts)))
        # reduceat borrows the next entry for empty slices. Skip empty rows
        # explicitly so an empty output receives exactly its bias.
        self.nonempty_outputs = np.flatnonzero(counts)

    @property
    def payload_bytes(self):
        return sum(array.nbytes for array in (
            self.values, self.input_indices, self.row_offsets, self.nonempty_outputs, self.bias
        ))

    def __call__(self, inputs):
        if inputs.ndim != 2 or inputs.shape[1] != self.input_size:
            raise ValueError("Inputs must have shape (batch, input_size).")
        outputs = np.broadcast_to(self.bias, (len(inputs), len(self.bias))).copy()
        if self.values.size:
            # Exactly one multiplication per stored weight per input example.
            products = inputs[:, self.input_indices] * self.values
            offsets = self.row_offsets[self.nonempty_outputs]
            outputs[:, self.nonempty_outputs] += np.add.reduceat(products, offsets, axis=1)
        return outputs
