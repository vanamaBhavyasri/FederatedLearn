import time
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

    print("=" * 70)
    print("FEDERATEDLEARN - PERFORMANCE ANALYSIS")
    print("=" * 70)

    clients = []
    validation_X = []
    validation_y = []

    # Load and split client datasets
    for client_number in range(1, 6):

        path = f"data/client_{client_number}_data.csv"

        dataset = pd.read_csv(path)

        X = dataset.drop(
            columns=["target"]
        ).to_numpy(dtype=float)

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

    print("\nDATASET INFORMATION")
    print("-" * 45)
    print("Number of clients:", len(clients))
    print("Validation records:", len(y_val))

    learning_rate = 0.5
    local_epoch_values = [1, 5, 10]
    total_rounds = 20

    results = []
    round_results = []

    for local_epochs in local_epoch_values:

        print("\n" + "=" * 70)
        print(f"LOCAL EPOCHS: {local_epochs}")
        print("=" * 70)

        global_weights = np.zeros(X_val.shape[1])
        global_bias = 0.0

        total_training_time = 0.0
        total_aggregation_time = 0.0

        for round_number in range(1, total_rounds + 1):

            round_start = time.perf_counter()

            client_updates = []
            client_training_time = 0.0

            # Measure local client training
            for client in clients:

                training_start = time.perf_counter()

                update = train_local_model(
                    client["X"],
                    client["y"],
                    global_weights,
                    global_bias,
                    learning_rate=learning_rate,
                    epochs=local_epochs
                )

                training_end = time.perf_counter()

                client_training_time += (
                    training_end - training_start
                )

                client_updates.append(update)

            # Measure server aggregation
            aggregation_start = time.perf_counter()

            aggregated = federated_averaging(client_updates)

            aggregation_end = time.perf_counter()

            aggregation_time = (
                aggregation_end - aggregation_start
            )

            global_weights = aggregated["weights"]
            global_bias = aggregated["bias"]

            round_end = time.perf_counter()

            round_time = round_end - round_start

            total_training_time += client_training_time
            total_aggregation_time += aggregation_time

            accuracy, loss = calculate_metrics(
                X_val,
                y_val,
                global_weights,
                global_bias
            )

            round_results.append({
                "local_epochs": local_epochs,
                "round": round_number,
                "client_training_time": client_training_time,
                "aggregation_time": aggregation_time,
                "round_time": round_time,
                "accuracy": accuracy,
                "loss": loss
            })

            print(
                f"Round {round_number:2d} | "
                f"Training: {client_training_time:.4f}s | "
                f"Aggregation: {aggregation_time:.6f}s | "
                f"Total: {round_time:.4f}s | "
                f"Accuracy: {accuracy:.2f}%"
            )

        results.append({
            "local_epochs": local_epochs,
            "total_rounds": total_rounds,
            "total_client_training_time": total_training_time,
            "total_aggregation_time": total_aggregation_time,
            "total_execution_time": (
                total_training_time + total_aggregation_time
            ),
            "average_round_time": (
                total_training_time + total_aggregation_time
            ) / total_rounds,
            "final_accuracy": accuracy,
            "final_loss": loss
        })

    # Save detailed round measurements
    pd.DataFrame(round_results).to_csv(
        "results/performance_round_details.csv",
        index=False
    )

    # Save configuration summary
    summary = pd.DataFrame(results)

    summary.to_csv(
        "results/performance_summary.csv",
        index=False
    )

    print("\n" + "=" * 70)
    print("PERFORMANCE SUMMARY")
    print("=" * 70)

    print(summary.to_string(index=False))

    print("\nResults saved:")
    print("results/performance_round_details.csv")
    print("results/performance_summary.csv")

    print("\nPERFORMANCE ANALYSIS COMPLETED")


if __name__ == "__main__":
    main()
