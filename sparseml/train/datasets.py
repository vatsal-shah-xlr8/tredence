"""Load local Fashion-MNIST files in the gzip-compressed IDX format."""

import gzip
import struct

import numpy as np


def _read_idx(path, expected_shape):
    with gzip.open(path, "rb") as file:
        contents = file.read()

    dimensions = len(expected_shape) + 1
    header_size = 4 * (1 + dimensions)
    if len(contents) < header_size:
        raise ValueError(f"Truncated IDX header in {path}.")
    magic, count, *shape = struct.unpack_from(f">{1 + dimensions}I", contents)
    if magic != 0x800 + dimensions or tuple(shape) != expected_shape or count == 0:
        raise ValueError(f"Unexpected IDX type or shape in {path}.")
    if len(contents) - header_size != count * int(np.prod(expected_shape)):
        raise ValueError(f"IDX payload size does not match the header in {path}.")
    array = np.frombuffer(contents, dtype=np.uint8, offset=header_size)
    return array.reshape(count, *expected_shape)


def _read_split(directory, prefix):
    images = _read_idx(directory / f"{prefix}-images-idx3-ubyte.gz", (28, 28))
    labels = _read_idx(directory / f"{prefix}-labels-idx1-ubyte.gz", ())
    if len(images) != len(labels) or np.any(labels >= 10):
        raise ValueError(f"Invalid Fashion-MNIST image/label pairs in {prefix}.")
    return images.reshape(-1, 784), labels


def load_fashion_mnist(directory, rng):
    """Select disjoint train/validation subsets and keep the official test split."""
    images, labels = _read_split(directory, "train")
    test_images, test_labels = _read_split(directory, "t10k")
    if len(labels) < 14_000:
        raise ValueError("Fashion-MNIST needs at least 14,000 training examples.")
    order = rng.permutation(len(labels))
    training, validation = order[:12_000], order[12_000:14_000]
    return (
        (images[training] / 255.0, labels[training]),
        (images[validation] / 255.0, labels[validation]),
        (test_images / 255.0, test_labels),
    )
