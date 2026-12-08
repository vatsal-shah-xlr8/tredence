import unittest

import numpy as np

from sparseml import Tensor, softmax_cross_entropy


def check_gradient(function, *inputs):
    """Compare reverse mode with central differences for a scalar objective."""
    arrays = [np.array(value, dtype=float, copy=True) for value in inputs]
    tensors = [Tensor(value, requires_grad=True) for value in arrays]
    function(*tensors).backward()
    epsilon = 1e-6
    for array, tensor in zip(arrays, tensors):
        expected = np.zeros_like(array)
        for index in np.ndindex(array.shape):
            original = array[index]
            array[index] = original + epsilon
            upper = function(*(Tensor(value) for value in arrays)).data
            array[index] = original - epsilon
            lower = function(*(Tensor(value) for value in arrays)).data
            array[index] = original
            expected[index] = (upper - lower) / (2 * epsilon)
        np.testing.assert_allclose(tensor.grad, expected, atol=1e-8, rtol=1e-6)


class AutodiffTests(unittest.TestCase):
    def test_broadcast_arithmetic(self):
        left = np.arange(1, 7).reshape(2, 3) / 4
        right = np.array([1.1, 1.7, 2.2])
        operations = {
            "add": lambda a, b: a + b,
            "sub": lambda a, b: a - b,
            "mul": lambda a, b: a * b,
            "div": lambda a, b: a / b,
        }
        for name, operation in operations.items():
            with self.subTest(operation=name):
                check_gradient(lambda a, b: operation(a, b).sum(), left, right)
                check_gradient(lambda a, b: operation(a, b).sum(), right, left)

    def test_reflected_operators(self):
        constant = np.array([2., 4.])
        for operation in (
            lambda a: constant + a,
            lambda a: constant - a,
            lambda a: constant * a,
            lambda a: constant / a,
            lambda a: constant @ a,
        ):
            with self.subTest(operation=operation):
                check_gradient(lambda a: operation(a).sum(), [1., 3.])

    def test_matmul(self):
        rng = np.random.default_rng(0)
        for left, right in (
            ((3,), (3,)),
            ((2, 3), (3,)),
            ((3,), (3, 4)),
            ((2, 3), (3, 4)),
            ((2, 1, 2, 3), (1, 3, 3, 2)),
            ((3,), (2, 3, 4)),
            ((2, 4, 3), (3,)),
        ):
            with self.subTest(left=left, right=right):
                check_gradient(lambda a, b: (a @ b).tanh().sum(),
                               rng.normal(size=left), rng.normal(size=right))

    def test_reductions(self):
        values = np.arange(24).reshape(2, 3, 4) / 10
        for method in ("sum", "mean"):
            for axes in (None, 0, -1, (-1, 0), ()):
                for keepdims in (False, True):
                    with self.subTest(method=method, axes=axes, keepdims=keepdims):
                        check_gradient(
                            lambda a: getattr(a, method)(axis=axes, keepdims=keepdims)
                            .tanh().sum(),
                            values,
                        )
        check_gradient(lambda a: a.mean(), 2.0)

    def test_activations(self):
        check_gradient(lambda a: a.relu().sum(), [-1.2, -0.4, 0.4, 1.2])
        check_gradient(lambda a: a.tanh().sum(), [-1.2, 0.0, 1.2])
        zero = Tensor(0, requires_grad=True)
        zero.relu().backward()
        self.assertEqual(zero.grad, 0)

    def test_softmax_cross_entropy(self):
        labels = np.array([0, 1])
        scores = np.array([[1.2, -0.2, 0.0], [-1.2, 0.1, 0.5]])
        check_gradient(lambda a: softmax_cross_entropy(a, labels), scores)
        check_gradient(lambda a: softmax_cross_entropy(a, labels), scores + 1000)
        logits = Tensor([[1000, -1000]], requires_grad=True)
        loss = softmax_cross_entropy(logits, [1])
        loss.backward()
        self.assertEqual(loss.data, 2000)
        np.testing.assert_array_equal(logits.grad, [[1, -1]])

    def test_shared_branch_and_repeated_backward(self):
        x = Tensor([2., 3.], requires_grad=True)
        squared = x * x
        result = squared + squared * x
        with self.assertRaises(ValueError):
            result.backward()
        result.backward([1., 2.])
        np.testing.assert_array_equal(x.grad, [16., 66.])
        result.backward([1., 2.])
        np.testing.assert_array_equal(x.grad, [32., 132.])

    def test_deep_graph(self):
        x = Tensor(1, requires_grad=True)
        result = x
        for _ in range(1500):
            result = result + 1
        result.backward()
        self.assertEqual(x.grad, 1)


if __name__ == "__main__":
    unittest.main()
