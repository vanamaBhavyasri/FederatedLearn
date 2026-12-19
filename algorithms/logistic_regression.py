
import numpy as np


class LogisticRegression:

    def __init__(self, learning_rate=0.01, epochs=100):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.weights = None
        self.bias = 0.0

    # Sigmoid activation function
    def sigmoid(self, z):
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))

    # Train the model using gradient descent
    def fit(self, X, y):

        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        if X.ndim != 2 or len(X) == 0:
            raise ValueError("X must be a non-empty 2D array.")

        if y.ndim != 1 or len(y) != len(X):
            raise ValueError("y must contain one label per sample.")

        if not np.all(np.isin(y, [0, 1])):
            raise ValueError("Labels must be either 0 or 1.")

        samples, features = X.shape

        self.weights = np.zeros(features)
        self.bias = 0.0

        for _ in range(self.epochs):

            linear_output = np.dot(X, self.weights) + self.bias

            predictions = self.sigmoid(linear_output)

            dw = np.dot(X.T, predictions - y) / samples
            db = np.sum(predictions - y) / samples

            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

        return self

    # Predict probabilities
    def predict_proba(self, X):

        if self.weights is None:
            raise ValueError("Model has not been trained yet.")

        X = np.asarray(X, dtype=float)

        if X.ndim != 2 or X.shape[1] != len(self.weights):
            raise ValueError("Invalid input dimensions.")

        linear_output = np.dot(X, self.weights) + self.bias

        return self.sigmoid(linear_output)

    # Predict class labels
    def predict(self, X):

        probabilities = self.predict_proba(X)

        return (probabilities >= 0.5).astype(int)
