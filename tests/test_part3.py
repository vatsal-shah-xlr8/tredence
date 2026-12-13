import unittest

import numpy as np

from sparseml import Tensor, softmax_cross_entropy
from sparseml.nn.layers import Linear, ReLU, Sequential
from sparseml.nn.optim import Adam
from sparseml.prune.criteria import empirical_fisher
from sparseml.prune.policy import cubic_budget, prune_to_count


class PruningTests(unittest.TestCase):
    def test_opposite_gradients_do_not_cancel_in_fisher(self):
        layer = Linear(1, 2, np.random.default_rng(0))
        layer.weight._replace([[0.0, 0.0]])
        model = Sequential(layer)
        features = np.ones((2, 1))
        labels = np.array([0, 1])
        softmax_cross_entropy(model(Tensor(features)), labels).backward()
        np.testing.assert_array_equal(layer.weight.grad, [[0.0, 0.0]])
        (diagonal,) = empirical_fisher(model, (features, labels), batch_size=2)
        np.testing.assert_array_equal(diagonal, [[0.25, 0.25]])
        self.assertIsNone(layer.weight.grad)

    def test_fisher_matches_individual_examples_with_uneven_batches(self):
        rng = np.random.default_rng(17)
        hidden, output = Linear(2, 3, rng), Linear(3, 2, rng)
        model = Sequential(hidden, ReLU(), output)
        features = rng.normal(size=(5, 2))
        labels = np.array([0, 1, 1, 0, 1])
        expected = [np.zeros_like(layer.weight.data) for layer in (hidden, output)]
        optimizer = Adam(model.parameters())
        for i, label in enumerate(labels):
            optimizer.zero_grad()
            loss = softmax_cross_entropy(model(Tensor(features[i:i + 1])), [label])
            loss.backward()
            for total, layer in zip(expected, (hidden, output)):
                total += layer.weight.grad**2

        actual = empirical_fisher(model, (features, labels), batch_size=2)
        for diagonal, total in zip(actual, expected):
            np.testing.assert_allclose(diagonal, total / len(labels), atol=1e-14)

    def test_exact_budget_ties_and_no_regrowth(self):
        rng = np.random.default_rng(0)
        first = Linear(1, 3, rng)
        second = Linear(1, 2, rng)
        weights = (first.weight, second.weight)
        scores = (np.array([[1., 2., 3.]]), np.array([[0., 1.]]))
        prune_to_count(weights, scores, 2)
        np.testing.assert_array_equal(first.weight.mask, [[False, True, True]])
        np.testing.assert_array_equal(second.weight.mask, [[False, True]])
        prune_to_count(weights, scores, 4)
        self.assertEqual(sum(np.count_nonzero(p.data) for p in weights), 1)
        for weight in weights:
            np.testing.assert_array_equal(weight.data[~weight.mask], 0)
        for layer in (first, second):
            self.assertTrue(layer.bias.mask.all())

    def test_cubic_ramp_has_dense_warmup_and_exact_final_budget(self):
        counts = [cubic_budget(epoch, 3, 15, 45_735) for epoch in range(21)]
        self.assertEqual(counts[:3], [0, 0, 0])
        self.assertEqual(counts[15:], [45_735] * 6)
        self.assertTrue(all(a <= b for a, b in zip(counts, counts[1:])))
        self.assertGreater(counts[3], counts[15] - counts[14])

    def test_pruned_layer_revives_at_zero_and_takes_a_fresh_adam_step(self):
        layer = Linear(1, 2, np.random.default_rng(0))
        model = Sequential(layer)
        optimizer = Adam(model.parameters(), learning_rate=0.01)
        inputs = Tensor([[1.]])
        for _ in range(160):
            optimizer.zero_grad()
            (model(inputs) * [[2., 3.]]).sum().backward()
            optimizer.step()

        prune_to_count([layer.weight], [np.array([[0., 1.]])], 1)
        before = model(inputs).data
        layer.weight.set_mask([[True, True]])
        np.testing.assert_array_equal(model(inputs).data, before)

        optimizer.zero_grad()
        (model(inputs) * [[4., 3.]]).sum().backward()
        optimizer.step()
        self.assertAlmostEqual(layer.weight.data[0, 0], -0.01 * 4 / (4 + 1e-8))


if __name__ == "__main__":
    unittest.main()
