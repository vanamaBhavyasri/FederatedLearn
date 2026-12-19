
import numpy as np
import pandas as pd

from algorithms.logistic_regression import LogisticRegression
from clients.local_trainer import train_local_model
from algorithms.fedavg import federated_averaging
from experiments.validation_experiment import stratified_split


def calculate_metrics(X, y, weights, bias):

    z = np.clip(np.dot(X, weights) + bias, -500, 500)
    probabilities = 1 / (1 + np.exp(-z))

    predictions = (probabilities >= 0.5).astype(int)

    probabilities = np.clip(
        probabilities, 1e-10, 1 - 1e-10
    )

    accuracy = np.mean(predictions == y) * 100

    loss = -np.mean(
        y * np.log(probabilities)
        + (1 - y) * np.log(1 - probabilities)
    )

    return accuracy, loss


def main():

    print("=" * 65)
    print("FEDERATEDLEARN - CONTROLLED COMPARISON")
    print("=" * 65)

    # Load all five client datasets
    client_datasets = []

    for client_number in range(1, 6):

        path = f"data/client_{client_number}_data.csv"
        dataset = pd.read_csv(path)

        client_datasets.append(dataset)

    combined = pd.concat(
        client_datasets,
        ignore_index=True
    )

    X = combined.drop(columns=["target"]).to_numpy(dtype=float)
    y = combined["target"].to_numpy(dtype=int)

    # Create one common training and validation split
    X_train, X_val, y_train, y_val = stratified_split(
        X, y, validation_ratio=0.2, seed=42
    )

    print("\nDATA INFORMATION")
    print("-" * 45)
    print("Total records:", len(X))
    print("Training records:", len(X_train))
    print("Validation records:", len(X_val))

    learning_rate = 0.5
    local_epochs = 30
    rounds = 50

    # EXPERIMENT A: CENTRALIZED LEARNING
    print("\n" + "=" * 65)
    print("EXPERIMENT A - CENTRALIZED LEARNING")
    print("=" * 65)

    centralized_model = LogisticRegression(
        learning_rate=learning_rate,
        epochs=local_epochs * rounds
    )

    centralized_model.fit(X_train, y_train)

    central_accuracy, central_loss = calculate_metrics(
        X_val,
        y_val,
        centralized_model.weights,
        centralized_model.bias
    )

    print(f"Learning rate: {learning_rate}")
    print(f"Epochs: {local_epochs * rounds}")
    print(f"Validation accuracy: {central_accuracy:.2f}%")
    print(f"Validation loss: {central_loss:.6f}")

    # EXPERIMENT B: FEDERATED LEARNING
    print("\n" + "=" * 65)
    print("EXPERIMENT B - FEDERATED LEARNING")
    print("=" * 65)

    # Split the same training records among five clients
    rng = np.random.default_rng(42)
    indices = rng.permutation(len(X_train))
    client_indices = np.array_split(indices, 5)

    clients = []

    for client_number, client_index in enumerate(
        client_indices, start=1
    ):

        clients.append({
            "X": X_train[client_index],
            "y": y_train[client_index]
        })

        print(
            f"Client {client_number}: "
            f"{len(client_index)} records"
        )

    global_weights = np.zeros(X_train.shape[1])
    global_bias = 0.0

    for round_number in range(1, rounds + 1):

        client_updates = []

        for client in clients:

            update = train_local_model(
                client["X"],
                client["y"],
                global_weights,
                global_bias,
                learning_rate=learning_rate,
                epochs=local_epochs
            )

            client_updates.append(update)

        aggregated = federated_averaging(client_updates)

        global_weights = aggregated["weights"]
        global_bias = aggregated["bias"]

        if round_number in [1, 10, 20, 30, 40, 50]:

            accuracy, loss = calculate_metrics(
                X_val,
                y_val,
                global_weights,
                global_bias
            )

            print(
                f"Round {round_number:2d} | "
                f"Accuracy: {accuracy:.2f}% | "
                f"Loss: {loss:.6f}"
            )

    federated_accuracy, federated_loss = calculate_metrics(
        X_val,
        y_val,
        global_weights,
        global_bias
    )

    # FINAL COMPARISON
    print("\n" + "=" * 65)
    print("FINAL CONTROLLED COMPARISON")
    print("=" * 65)

    print("\nCENTRALIZED")
    print(f"Accuracy: {central_accuracy:.2f}%")
    print(f"Loss: {central_loss:.6f}")

    print("\nFEDERATED")
    print(f"Accuracy: {federated_accuracy:.2f}%")
    print(f"Loss: {federated_loss:.6f}")

    print("\nACCURACY DIFFERENCE")
    print(
        f"{federated_accuracy - central_accuracy:+.2f} "
        "percentage points"
    )

    print("\nCONTROLLED COMPARISON COMPLETED")


if __name__ == "__main__":
    main()
