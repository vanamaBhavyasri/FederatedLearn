
import numpy as np
import pandas as pd

from clients.local_trainer import train_local_model
from algorithms.fedavg import federated_averaging

print("=" * 65)
print("FEDERATEDLEARN - CORRECT NON-IID FEDERATED EXPERIMENT")
print("=" * 65)

# Experiment settings
NUMBER_OF_CLIENTS = 5
ROUNDS = 50
LOCAL_EPOCHS = 30
LEARNING_RATE = 0.5
NUMBER_OF_FEATURES = 11

# Load Non-IID client training data
clients = []

print("\nCLIENT INFORMATION")
print("-" * 45)

for i in range(1, NUMBER_OF_CLIENTS + 1):

    data = pd.read_csv(f"data/non_iid_client_{i}.csv")

    X = data.drop(columns=["target"]).to_numpy(dtype=float)
    y = data["target"].to_numpy(dtype=float)

    clients.append((X, y))

    print(
        f"Client {i}: {len(X)} records | "
        f"Class 0: {int((y == 0).sum())} | "
        f"Class 1: {int((y == 1).sum())}"
    )

# Load separate validation dataset
validation = pd.read_csv("data/non_iid_validation.csv")

X_val = validation.drop(columns=["target"]).to_numpy(dtype=float)
y_val = validation["target"].to_numpy(dtype=int)

print("\nVALIDATION RECORDS:", len(X_val))

# Initialize global model parameters
global_weights = np.zeros(NUMBER_OF_FEATURES)
global_bias = 0.0


def calculate_metrics(X, y, weights, bias):

    z = np.clip(np.dot(X, weights) + bias, -500, 500)
    probabilities = 1 / (1 + np.exp(-z))

    predictions = (probabilities >= 0.5).astype(int)

    accuracy = np.mean(predictions == y)

    epsilon = 1e-15
    probabilities = np.clip(probabilities, epsilon, 1 - epsilon)

    loss = -np.mean(
        y * np.log(probabilities)
        + (1 - y) * np.log(1 - probabilities)
    )

    return accuracy, loss


print("\nTRAINING")
print("-" * 45)

# Federated training
for round_number in range(1, ROUNDS + 1):

    client_updates = []

    for X, y in clients:

        update = train_local_model(
            X,
            y,
            global_weights,
            global_bias,
            learning_rate=LEARNING_RATE,
            epochs=LOCAL_EPOCHS
        )

        client_updates.append(update)

    aggregated = federated_averaging(client_updates)

    global_weights = aggregated["weights"]
    global_bias = aggregated["bias"]

    if round_number in [1, 5, 10, 20, 30, 40, 50]:

        accuracy, loss = calculate_metrics(
            X_val,
            y_val,
            global_weights,
            global_bias
        )

        print(
            f"Round {round_number:2d} | "
            f"Accuracy: {accuracy * 100:.2f}% | "
            f"Loss: {loss:.6f}"
        )

# Final validation results
accuracy, loss = calculate_metrics(
    X_val,
    y_val,
    global_weights,
    global_bias
)

print("\n" + "=" * 65)
print("FINAL NON-IID RESULTS")
print("=" * 65)

print(f"Validation accuracy: {accuracy * 100:.2f}%")
print(f"Validation loss: {loss:.6f}")

# Save the trained global model
np.savez(
    "models/non_iid_global_model.npz",
    weights=global_weights,
    bias=global_bias
)

print("\nModel saved to models/non_iid_global_model.npz")
print("\nNON-IID EXPERIMENT COMPLETED")
