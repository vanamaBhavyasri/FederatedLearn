
import numpy as np
import pandas as pd

from clients.local_trainer import train_local_model
from algorithms.fedavg import federated_averaging
from experiments.validation_experiment import stratified_split


def calculate_metrics(X, y, weights, bias):

    z = np.dot(X, weights) + bias
    z = np.clip(z, -500, 500)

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
    print("FEDERATEDLEARN - EXTENDED ROUND EXPERIMENT")
    print("=" * 65)

    clients = []
    validation_X = []
    validation_y = []

    for client_number in range(1, 6):

        dataset = pd.read_csv(
            f"data/client_{client_number}_data.csv"
        )

        X = dataset.drop(columns=["target"]).to_numpy(dtype=float)
        y = dataset["target"].to_numpy(dtype=int)

        X_train, X_val, y_train, y_val = stratified_split(
            X,
            y,
            validation_ratio=0.2,
            seed=42 + client_number
        )

        clients.append({
            "X": X_train,
            "y": y_train
        })

        validation_X.append(X_val)
        validation_y.append(y_val)

    X_val = np.concatenate(validation_X)
    y_val = np.concatenate(validation_y)

    learning_rate = 0.5
    local_epoch_values = [10, 20, 30]
    total_rounds = 50

    checkpoints = [1, 5, 10, 20, 30, 40, 50]

    for local_epochs in local_epoch_values:

        print("\n" + "=" * 65)
        print(f"LOCAL EPOCHS: {local_epochs}")
        print("=" * 65)

        global_weights = np.zeros(X_val.shape[1])
        global_bias = 0.0

        for round_number in range(1, total_rounds + 1):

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

            if round_number in checkpoints:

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

    print("\n" + "=" * 65)
    print("EXTENDED ROUND EXPERIMENT COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
