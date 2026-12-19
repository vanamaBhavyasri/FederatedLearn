
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"


def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))


def calculate_loss(y, probabilities):

    probabilities = np.clip(
        probabilities, 1e-15, 1 - 1e-15
    )

    return -np.mean(
        y * np.log(probabilities)
        + (1 - y) * np.log(1 - probabilities)
    )


def run_experiment():

    print("=" * 60)
    print("FEDERATEDLEARN - CONVERGENCE EXPERIMENT")
    print("=" * 60)

    # Combine five client training datasets
    train_parts = []

    for i in range(1, 6):
        path = DATA_DIR / f"client_{i}_data.csv"
        train_parts.append(pd.read_csv(path))

    train_data = pd.concat(train_parts, ignore_index=True)

    # Load independent test dataset
    test_data = pd.read_csv(DATA_DIR / "test_dataset.csv")

    X_train = train_data.drop(columns=["target"]).to_numpy(dtype=float)
    y_train = train_data["target"].to_numpy(dtype=float)

    X_test = test_data.drop(columns=["target"]).to_numpy(dtype=float)
    y_test = test_data["target"].to_numpy(dtype=float)

    learning_rate = 0.1
    checkpoints = [100, 500, 1000, 2500, 5000, 10000]

    weights = np.zeros(X_train.shape[1])
    bias = 0.0

    samples = len(X_train)

    print("\nTraining records:", samples)
    print("Testing records:", len(X_test))
    print("Learning rate:", learning_rate)

    print("\nCONVERGENCE RESULTS")
    print("-" * 60)

    for epoch in range(1, max(checkpoints) + 1):

        probabilities = sigmoid(
            np.dot(X_train, weights) + bias
        )

        dw = np.dot(
            X_train.T, probabilities - y_train
        ) / samples

        db = np.sum(probabilities - y_train) / samples

        weights -= learning_rate * dw
        bias -= learning_rate * db

        if epoch in checkpoints:

            train_prob = sigmoid(
                np.dot(X_train, weights) + bias
            )

            test_prob = sigmoid(
                np.dot(X_test, weights) + bias
            )

            train_loss = calculate_loss(
                y_train, train_prob
            )

            test_loss = calculate_loss(
                y_test, test_prob
            )

            test_predictions = (
                test_prob >= 0.5
            ).astype(int)

            accuracy = np.mean(
                test_predictions == y_test
            ) * 100

            class_0 = np.sum(test_predictions == 0)
            class_1 = np.sum(test_predictions == 1)

            print(f"\nEpoch: {epoch}")
            print(f"Training loss: {train_loss:.6f}")
            print(f"Testing loss:  {test_loss:.6f}")
            print(f"Test accuracy: {accuracy:.2f}%")
            print(f"Predicted Class 0: {class_0}")
            print(f"Predicted Class 1: {class_1}")

    print("\nCONVERGENCE EXPERIMENT COMPLETED")


if __name__ == "__main__":
    run_experiment()
