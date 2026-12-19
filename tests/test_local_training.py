
import unittest
import numpy as np

from clients.local_trainer import train_local_model


class LocalTrainingTest(unittest.TestCase):

    def setUp(self):
        np.random.seed(42)

        self.X = np.random.randn(100, 2)
        self.y = (self.X[:, 0] + self.X[:, 1] > 0).astype(int)

        self.global_weights = np.zeros(2)
        self.global_bias = 0.0

    def test_training_returns_result(self):
        result = train_local_model(
            self.X,
            self.y,
            self.global_weights,
            self.global_bias,
            learning_rate=0.1,
            epochs=100
        )

        self.assertIsInstance(result, dict)

    def test_result_contains_required_fields(self):
        result = train_local_model(
            self.X, self.y,
            self.global_weights,
            self.global_bias,
            learning_rate=0.1,
            epochs=100
        )

        self.assertIn("weights", result)
        self.assertIn("bias", result)
        self.assertIn("samples", result)

    def test_sample_count(self):
        result = train_local_model(
            self.X, self.y,
            self.global_weights,
            self.global_bias,
            learning_rate=0.1,
            epochs=100
        )

        self.assertEqual(result["samples"], 100)

    def test_weights_shape(self):
        result = train_local_model(
            self.X, self.y,
            self.global_weights,
            self.global_bias,
            learning_rate=0.1,
            epochs=100
        )

        self.assertEqual(result["weights"].shape, (2,))

    def test_parameters_are_finite(self):
        result = train_local_model(
            self.X, self.y,
            self.global_weights,
            self.global_bias,
            learning_rate=0.1,
            epochs=100
        )

        self.assertTrue(np.all(np.isfinite(result["weights"])))
        self.assertTrue(np.isfinite(result["bias"]))

    def test_training_updates_weights(self):
        result = train_local_model(
            self.X, self.y,
            self.global_weights,
            self.global_bias,
            learning_rate=0.1,
            epochs=100
        )

        self.assertFalse(
            np.allclose(result["weights"], self.global_weights)
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
