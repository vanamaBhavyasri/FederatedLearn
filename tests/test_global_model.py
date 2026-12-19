
import unittest
import numpy as np

from server.global_model import GlobalModel


class GlobalModelTest(unittest.TestCase):

    def setUp(self):
        self.model = GlobalModel(number_of_features=11)

    def test_initial_weights(self):
        self.assertEqual(len(self.model.weights), 11)
        np.testing.assert_array_equal(
            self.model.weights,
            np.zeros(11)
        )

    def test_initial_bias(self):
        self.assertEqual(self.model.bias, 0.0)

    def test_initial_round_number(self):
        self.assertEqual(self.model.round_number, 0)

    def test_update_parameters(self):
        new_weights = [0.5] * 11
        new_bias = 0.25

        self.model.update_parameters(new_weights, new_bias)

        np.testing.assert_array_equal(
            self.model.weights,
            np.array(new_weights)
        )
        self.assertEqual(self.model.bias, new_bias)

    def test_round_number_increases(self):
        self.model.update_parameters([0.5] * 11, 0.25)
        self.assertEqual(self.model.round_number, 1)

    def test_get_parameters(self):
        parameters = self.model.get_parameters()

        self.assertIn("weights", parameters)
        self.assertIn("bias", parameters)
        self.assertEqual(len(parameters["weights"]), 11)

    def test_invalid_weight_dimensions(self):
        with self.assertRaises(ValueError):
            self.model.update_parameters([0.5, 0.6], 0.25)

    def test_non_finite_weights(self):
        weights = [0.5] * 10 + [float("nan")]

        with self.assertRaises(ValueError):
            self.model.update_parameters(weights, 0.25)

    def test_non_finite_bias(self):
        with self.assertRaises(ValueError):
            self.model.update_parameters([0.5] * 11, float("nan"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
