import unittest

import numpy as np

from sparseml import Parameter, SGD, prune_to_sparsity


class PruningTests(unittest.TestCase):
    def test_masked_gradient_matches_finite_differences(self):
        mask = [False, True, False]
        inputs = np.array([7., 3., 5.])
        values = np.array([2., 1., -3.])

        def evaluate(weights):
            parameter = Parameter(weights)
            parameter.set_mask(mask)
            effective = parameter.tensor()
            return parameter, effective, (effective * inputs).sum()

        parameter, effective, loss = evaluate(values)
        np.testing.assert_array_equal(effective.data, [0., 1., 0.])
        loss.backward()
        epsilon = 1e-6
        expected = []
        for direction in np.eye(values.size):
            upper = evaluate(values + epsilon * direction)[2].data
            lower = evaluate(values - epsilon * direction)[2].data
            expected.append((upper - lower) / (2 * epsilon))
        np.testing.assert_allclose(parameter.grad, expected, atol=1e-8)
        np.testing.assert_array_equal(parameter.grad, [0., 3., 0.])

    def test_scalar_parameter(self):
        parameter = Parameter(2.)
        optimizer = SGD([parameter], learning_rate=0.25)
        parameter.tensor().backward()
        optimizer.step()
        self.assertEqual(parameter.data, 1.75)
        parameter.set_mask(False)
        parameter.tensor().backward()
        optimizer.step()
        self.assertEqual(parameter.data, 0.)

    def test_pruned_then_revived_connection_resets_momentum(self):
        parameter = Parameter([2., 2.])
        optimizer = SGD([parameter], learning_rate=0.25, momentum=0.5)
        (parameter.tensor() * 4).sum().backward()
        optimizer.step()
        np.testing.assert_array_equal(parameter.data, [1., 1.])

        parameter.set_mask([False, True])
        (parameter.tensor() * 2).sum().backward()
        np.testing.assert_array_equal(parameter.grad, [0., 2.])
        optimizer.step()
        np.testing.assert_array_equal(parameter.data, [0., 0.])

        parameter.set_mask([True, True])
        (parameter.tensor() * 2).sum().backward()
        np.testing.assert_array_equal(parameter.grad, [2., 2.])
        optimizer.step()
        np.testing.assert_array_equal(parameter.data, [-0.5, -1.0])

    def test_prune_and_revive_between_optimizer_steps(self):
        parameter = Parameter([2., 2.])
        optimizer = SGD([parameter], learning_rate=0.25, momentum=0.5)
        parameter.tensor().sum().backward()
        optimizer.step()
        parameter.set_mask([False, True])
        parameter.set_mask([True, True])
        parameter.tensor().sum().backward()
        optimizer.step()
        np.testing.assert_array_equal(parameter.data, [-0.25, 1.375])

    def test_old_graph_preserves_its_forward_values_and_mask(self):
        parameter = Parameter([2., 3.])
        previous = parameter.tensor()
        old_loss = (previous * previous).sum()
        parameter.set_mask([False, True])
        parameter.tensor().sum().backward()
        old_loss.backward()
        np.testing.assert_array_equal(previous.grad, [4., 6.])
        np.testing.assert_array_equal(parameter.grad, [0., 1.])

    def test_global_pruning_counts_connections(self):
        first = Parameter([[2., 0.], [-1., 4.]])
        second = Parameter([1., 5., 7., 3.])
        prune_to_sparsity([first, second], 0.75)
        np.testing.assert_array_equal(first.mask, [[False, False], [False, False]])
        np.testing.assert_array_equal(second.mask, [False, True, True, False])
        self.assertEqual(np.count_nonzero(first.data) + np.count_nonzero(second.data), 2)
        prune_to_sparsity([first, second], 0.75)
        np.testing.assert_array_equal(second.mask, [False, True, True, False])


if __name__ == "__main__":
    unittest.main()
