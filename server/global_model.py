
import numpy as np


class GlobalModel:

    def __init__(self, number_of_features=11):
        self.weights = np.zeros(number_of_features)
        self.bias = 0.0
        self.round_number = 0

    def get_parameters(self):
        return {
            "weights": self.weights.tolist(),
            "bias": float(self.bias)
        }

    def update_parameters(self, weights, bias):
        weights = np.asarray(weights, dtype=float)

        if weights.shape != self.weights.shape:
            raise ValueError("Invalid weight dimensions.")

        if not np.all(np.isfinite(weights)) or not np.isfinite(bias):
            raise ValueError("Model parameters must be finite.")

        self.weights = weights.copy()
        self.bias = float(bias)
        self.round_number += 1

    def display(self):
        print("Global Model")
        print("Round:", self.round_number)
        print("Weights:", self.weights)
        print("Bias:", self.bias)
