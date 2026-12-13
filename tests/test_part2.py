import unittest

import numpy as np

from sparseml import Parameter
from sparseml.nn.optim import Adam
from sparseml.train.spiral import train


def update(optimizer, parameter, gradient):
    optimizer.zero_grad()
    (parameter.tensor() * gradient).sum().backward()
    optimizer.step()


class AdamTests(unittest.TestCase):
    def test_two_steps_match_hand_calculation(self):
        parameter = Parameter(1.0)
        adam = Adam([parameter], learning_rate=0.1, beta1=0.5, beta2=0.5)
        update(adam, parameter, 2)
        update(adam, parameter, -2)
        # After bias correction, the second step has m_hat = -2/3 and v_hat = 4.
        expected = 1 - 0.1 * 2 / (2 + 1e-8) + 0.1 * (2 / 3) / (2 + 1e-8)
        self.assertAlmostEqual(float(parameter.data), expected)

    def test_revived_weight_matches_fresh_adam(self):
        parameter = Parameter([2.0, 2.0])
        adam = Adam([parameter], learning_rate=0.01)
        continuous = Parameter(2.0)
        control = Adam([continuous], learning_rate=0.01)
        for _ in range(200):
            update(adam, parameter, [2, 3])
            update(control, continuous, 3)

        # Both changes happen before the optimizer sees another step.
        parameter.set_mask([False, True])
        parameter.set_mask([True, True])
        fresh = Parameter(0.0)
        fresh_adam = Adam([fresh], learning_rate=0.01)
        for gradient in (4, -2, 6):
            update(adam, parameter, [gradient, 3])
            update(fresh_adam, fresh, gradient)
            update(control, continuous, 3)
            np.testing.assert_allclose(parameter.data, [fresh.data, continuous.data],
                                       rtol=0, atol=1e-14)

    def test_masked_coordinate_stays_zero_across_updates(self):
        parameter = Parameter([1.0, 1.0])
        adam = Adam([parameter])
        update(adam, parameter, [3, 3])
        parameter.set_mask([False, True])
        for _ in range(3):
            update(adam, parameter, [5, 3])
            self.assertEqual(parameter.data[0], 0)
        state = adam._states[0]
        self.assertEqual((state.first[0], state.second[0], state.steps[0]), (0, 0, 0))

    def test_nonfinite_gradient_does_not_partially_update(self):
        first, second = Parameter(1.0), Parameter(1.0)
        adam = Adam([first, second])
        first.tensor().backward()
        second.tensor().backward(np.nan)
        with self.assertRaises(FloatingPointError):
            adam.step()
        self.assertEqual((first.data.item(), second.data.item()), (1, 1))
        self.assertEqual(adam._states[0].steps.item(), 0)


class TrainingTests(unittest.TestCase):
    def test_spiral_training_reduces_validation_loss(self):
        history = train(epochs=15)
        self.assertEqual(len(history), 16)
        for row in history:
            self.assertTrue(np.isfinite(list(row.values())).all())
        self.assertLess(history[-1]["validation_loss"], history[0]["validation_loss"])
        self.assertGreater(history[-1]["validation_accuracy"], 0.75)


if __name__ == "__main__":
    unittest.main()
