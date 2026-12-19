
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


def train_and_evaluate(X_train, y_train, X_test, y_test, learning_rate):

    weights = np.zeros(X_train.shape[1])
    bias = 0.0

    epochs = 5000
    samples = len(X_train)

    for _ in range(epochs):

        probabilities = sigmoid(
            np.dot(X_train, weights) + bias
        )

        dw = np.dot(
            X_train.T, probabilities - y_train
        ) / samples

        db = np.sum(probabilities - y_train) / samples

        weights -= learning_rate * dw
        bias -= learning_rate * db

    test_probabilities = sigmoid(
        np.dot(X_test, weights) + bias
    )

    predictions = (
        test_probabilities >= 0.5
    ).astype(int)

    accuracy = np.mean(
        predictions == y_test
    ) * 100

    loss = calculate_loss(
        y_test, test_probabilities
    )

    return accuracy, loss, np.sum(predictions == 0), np.sum(predictions == 1)


def main():

    print("=" * 60)
    print("FEDERATEDLEARN - LEARNING RATE EXPERIMENT")
    print("=" * 60)

    train_parts = []

    for i in range(1, 6):

        path = DATA_DIR / f"client_{i}_data.csv"
        train_parts.append(pd.read_csv(path))

    train_data = pd.concat(
        train_parts,
        ignore_index=True
    )

    test_data = pd.read_csv(
        DATA_DIR / "test_dataset.csv"
    )

    X_train = train_data.drop(
        columns=["target"]
    ).to_numpy(dtype=float)

    y_train = train_data["target"].to_numpy(dtype=float)

    X_test = test_data.drop(
        columns=["target"]
    ).to_numpy(dtype=float)

    y_test = test_data["target"].to_numpy(dtype=float)

    learning_rates = [0.01, 0.05, 0.1, 0.2, 0.5]

    print("\nEpochs: 5000")
    print("\nRESULTS")
    print("-" * 60)

    for rate in learning_rates:

        accuracy, loss, class_0, class_1 = train_and_evaluate(
            X_train,
            y_train,
            X_test,
            y_test,
            rate
        )

        print(f"\nLearning rate: {rate}")
        print(f"Test accuracy: {accuracy:.2f}%")
        print(f"Test loss: {loss:.6f}")
        print(f"Predicted Class 0: {class_0}")
        print(f"Predicted Class 1: {class_1}")

    print("\nLEARNING RATE EXPERIMENT COMPLETED")


if __name__ == "__main__":
    main()
