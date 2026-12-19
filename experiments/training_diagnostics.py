
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "data" / "client_1_data.csv"


def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))


def calculate_loss(X, y, weights, bias):

    probabilities = sigmoid(
        np.dot(X, weights) + bias
    )

    probabilities = np.clip(
        probabilities, 1e-15, 1 - 1e-15
    )

    return -np.mean(
        y * np.log(probabilities)
        + (1 - y) * np.log(1 - probabilities)
    )


def run_diagnostics():

    print("=" * 55)
    print("FEDERATEDLEARN - TRAINING DIAGNOSTICS")
    print("=" * 55)

    data = pd.read_csv(DATA_PATH)

    X = data.drop(columns=["target"]).to_numpy(dtype=float)
    y = data["target"].to_numpy(dtype=float)

    samples, features = X.shape

    weights = np.zeros(features)
    bias = 0.0

    learning_rate = 0.01
    epochs = 1000

    print("\nTraining records:", samples)
    print("Features:", features)

    print("\nInitial target distribution:")
    print(pd.Series(y).value_counts().sort_index())

    print("\nInitial loss:")
    print(calculate_loss(X, y, weights, bias))

    checkpoints = [1, 10, 50, 100, 250, 500, 750, 1000]

    print("\nTRAINING LOSS")
    print("----------------")

    for epoch in range(1, epochs + 1):

        predictions = sigmoid(
            np.dot(X, weights) + bias
        )

        dw = np.dot(X.T, predictions - y) / samples
        db = np.sum(predictions - y) / samples

        weights -= learning_rate * dw
        bias -= learning_rate * db

        if epoch in checkpoints:

            loss = calculate_loss(
                X, y, weights, bias
            )

            print(f"Epoch {epoch:4d} | Loss: {loss:.6f}")

    probabilities = sigmoid(
        np.dot(X, weights) + bias
    )

    predictions = (probabilities >= 0.5).astype(int)

    print("\nFINAL TRAINING ANALYSIS")
    print("-----------------------")
    print("Final bias:", bias)
    print("Minimum probability:", probabilities.min())
    print("Maximum probability:", probabilities.max())
    print("Mean probability:", probabilities.mean())
    print("Predicted Class 0:", np.sum(predictions == 0))
    print("Predicted Class 1:", np.sum(predictions == 1))

    print("\nDIAGNOSTICS COMPLETED")


if __name__ == "__main__":
    run_diagnostics()
