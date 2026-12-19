
import numpy as np
from algorithms.logistic_regression import LogisticRegression


def train_local_model(X, y, global_weights=None, global_bias=0.0,
                      learning_rate=0.01, epochs=100):

    model = LogisticRegression(
        learning_rate=learning_rate,
        epochs=epochs
    )

    # Start from global model parameters
    if global_weights is not None:
        model.weights = np.array(global_weights, dtype=float)
        model.bias = float(global_bias)

        samples, features = X.shape

        for _ in range(epochs):
            predictions = model.predict_proba(X)

            dw = np.dot(X.T, predictions - y) / samples
            db = np.sum(predictions - y) / samples

            model.weights -= learning_rate * dw
            model.bias -= learning_rate * db

    else:
        model.fit(X, y)

    return {
        "weights": model.weights.copy(),
        "bias": float(model.bias),
        "samples": len(X)
    }
