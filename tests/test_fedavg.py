
import unittest
import numpy as np

from algorithms.fedavg import federated_averaging


class FedAvgTest(unittest.TestCase):

    def setUp(self):
        self.client_updates = [
            {"weights": [1.0, 2.0], "bias": 0.1, "samples": 10},
            {"weights": [3.0, 4.0], "bias": 0.2, "samples": 20},
            {"weights": [5.0, 6.0], "bias": 0.3, "samples": 30},
            {"weights": [7.0, 8.0], "bias": 0.4, "samples": 20},
            {"weights": [9.0, 10.0], "bias": 0.5, "samples": 20}
        ]

    def test_aggregation_weights(self):
        result = federated_averaging(self.client_updates)

        np.testing.assert_allclose(
            result["weights"],
            [5.4, 6.4]
        )

    def test_aggregation_bias(self):
        result = federated_averaging(self.client_updates)

        self.assertAlmostEqual(result["bias"], 0.32)

    def test_result_contains_required_fields(self):
        result = federated_averaging(self.client_updates)

        self.assertIn("weights", result)
        self.assertIn("bias", result)

    def test_empty_updates(self):
        with self.assertRaises(ValueError):
            federated_averaging([])

    def test_zero_samples(self):
        updates = [
            {"weights": [1.0, 2.0], "bias": 0.1, "samples": 0}
        ]

        with self.assertRaises(ValueError):
            federated_averaging(updates)


if __name__ == "__main__":
    unittest.main(verbosity=2)
