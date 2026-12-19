
import numpy as np
import pandas as pd

from algorithms.logistic_regression import LogisticRegression
from experiments.validation_experiment import stratified_split


def calculate_loss(y_true, probabilities):
    probabilities = np.clip(probabilities, 1e-10, 1 - 1e-10)

    return -np.mean(
        y_true * np.log(probabilities)
        + (1 - y_true) * np.log(1 - probabilities)
    )


def main():

    print("=" * 60)
    print("FEDERATEDLEARN - EPOCH EXPERIMENT")
    print("=" * 60)

    client_data = []

    for client_number in range(1, 6):
        path = f"data/client_{client_number}_data.csv"
        client_data.append(pd.read_csv(path))

    dataset = pd.concat(client_data, ignore_index=True)

    X = dataset.drop(columns=["target"]).to_numpy(dtype=float)
    y = dataset["target"].to_numpy(dtype=int)

    X_train, X_val, y_train, y_val = stratified_split(X, y)

    learning_rate = 0.5
    epoch_values = [1000, 2500, 5000, 7500, 10000]

    results = []

    for epochs in epoch_values:

        model = LogisticRegression(
            learning_rate=learning_rate,
            epochs=epochs
        )

        model.fit(X_train, y_train)

        probabilities = model.predict_proba(X_val)
        predictions = (probabilities >= 0.5).astype(int)

        accuracy = np.mean(predictions == y_val) * 100
        loss = calculate_loss(y_val, probabilities)

        results.append({
            "epochs": epochs,
            "accuracy": accuracy,
            "loss": loss
        })

        print(f"\nEpochs: {epochs}")
        print(f"Validation accuracy: {accuracy:.2f}%")
        print(f"Validation loss: {loss:.6f}")

    best = min(results, key=lambda item: item["loss"])

    print("\n" + "=" * 60)
    print("BEST EPOCH CONFIGURATION")
    print("=" * 60)
    print("Learning rate:", learning_rate)
    print("Epochs:", best["epochs"])
    print(f"Validation accuracy: {best['accuracy']:.2f}%")
    print(f"Validation loss: {best['loss']:.6f}")

    print("\nEPOCH EXPERIMENT COMPLETED")


if __name__ == "__main__":
    main()
