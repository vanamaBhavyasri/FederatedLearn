
import unittest
import numpy as np

from algorithms.logistic_regression import LogisticRegression


class LogisticRegressionTest(unittest.TestCase):

    def setUp(self):
        np.random.seed(42)

        self.X = np.random.randn(200, 2)
        self.y = (self.X[:, 0] + self.X[:, 1] > 0).astype(int)

        self.model = LogisticRegression(
            learning_rate=0.1,
            epochs=1000
        )

    def test_model_training(self):
        self.model.fit(self.X, self.y)
        self.assertIsNotNone(self.model.weights)
        self.assertEqual(len(self.model.weights), 2)

    def test_prediction_shape(self):
        self.model.fit(self.X, self.y)
        predictions = self.model.predict(self.X)
        self.assertEqual(len(predictions), len(self.y))

    def test_prediction_classes(self):
        self.model.fit(self.X, self.y)
        predictions = self.model.predict(self.X)
        self.assertTrue(np.all(np.isin(predictions, [0, 1])))

    def test_probability_range(self):
        self.model.fit(self.X, self.y)
        probabilities = self.model.predict_proba(self.X)
        self.assertTrue(np.all(probabilities >= 0))
        self.assertTrue(np.all(probabilities <= 1))

    def test_model_accuracy(self):
        self.model.fit(self.X, self.y)
        predictions = self.model.predict(self.X)
        accuracy = np.mean(predictions == self.y)
        self.assertGreater(accuracy, 0.90)


if __name__ == "__main__":
    unittest.main(verbosity=2)
