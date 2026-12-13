import unittest

import numpy as np

from sparseml.nn.sparse_inference import SparseLinear


class SparseInferenceTests(unittest.TestCase):
    def test_matches_dense_with_leading_middle_and_trailing_empty_outputs(self):
        weight = np.array([[0., 2., 0., -1., 0.], [0., 0., 0., 3., 0.]])
        bias = np.array([1., 2., 3., 4., 5.])
        inputs = np.array([[4., -2.], [-3., 1.]])
        layer = SparseLinear(weight, bias)
        np.testing.assert_array_equal(layer(inputs), inputs @ weight + bias)
        np.testing.assert_array_equal(layer.input_indices, [0, 0, 1])
        self.assertEqual(layer.values.size, 3)

    def test_all_zero_weights_return_only_bias(self):
        layer = SparseLinear(np.zeros((3, 2)), np.array([1., -1.]))
        np.testing.assert_array_equal(layer(np.ones((2, 3))), [[1., -1.], [1., -1.]])
        self.assertEqual(layer.values.size, 0)
        self.assertEqual(layer(np.empty((0, 3))).shape, (0, 2))


if __name__ == "__main__":
    unittest.main()
