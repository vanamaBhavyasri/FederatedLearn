
import numpy as np
import pandas as pd

from clients.local_trainer import train_local_model
from algorithms.fedavg import federated_averaging

print("=" * 65)
print("FEDERATEDLEARN - PARTIAL CLIENT PARTICIPATION")
print("=" * 65)

# Experiment settings
NUMBER_OF_CLIENTS = 5
ROUNDS = 50
LOCAL_EPOCHS = 30
LEARNING_RATE = 0.5
NUMBER_OF_FEATURES = 11
PARTICIPATION_RATE = 0.6

# Load the same training records
files = [
    f"data/client_{i}_data.csv"
    for i in range(1, 6)
]

data = pd.concat(
    [pd.read_csv(file) for file in files],
    ignore_index=True
)

# Create the same stratified training/validation split
train_parts = []
validation_parts = []

for class_value in [0, 1]:

    class_data = data[
        data["target"] == class_value
    ].sample(
        frac=1,
        random_state=42 + class_value
    ).reset_index(drop=True)

    validation_count = round(len(class_data) * 0.20)

    validation_parts.append(
        class_data.iloc[:validation_count]
    )

    train_parts.append(
        class_data.iloc[validation_count:]
    )

train_data = pd.concat(
    train_parts,
    ignore_index=True
).sample(frac=1, random_state=42).reset_index(drop=True)

validation_data = pd.concat(
    validation_parts,
    ignore_index=True
).sample(frac=1, random_state=42).reset_index(drop=True)

X_train = train_data.drop(columns=["target"]).to_numpy(dtype=float)
y_train = train_data["target"].to_numpy(dtype=float)

X_val = validation_data.drop(columns=["target"]).to_numpy(dtype=float)
y_val = validation_data["target"].to_numpy(dtype=int)

# Create five IID clients
rng = np.random.default_rng(42)
indices = rng.permutation(len(X_train))
client_indices = np.array_split(indices, NUMBER_OF_CLIENTS)

clients = []

for client_id, client_index in enumerate(client_indices, 1):

    X = X_train[client_index]
    y = y_train[client_index]

    clients.append((X, y))

    print(
        f"Client {client_id}: {len(X)} records"
    )

# Validation metrics
def calculate_metrics(weights, bias):

    z = np.clip(X_val @ weights + bias, -500, 500)
    probabilities = 1 / (1 + np.exp(-z))

    predictions = (probabilities >= 0.5).astype(int)

    accuracy = np.mean(predictions == y_val)

    probabilities = np.clip(
        probabilities, 1e-15, 1 - 1e-15
    )

    loss = -np.mean(
        y_val * np.log(probabilities)
        + (1 - y_val) * np.log(1 - probabilities)
    )

    return accuracy, loss


# Initialize global model
global_weights = np.zeros(NUMBER_OF_FEATURES)
global_bias = 0.0

print("\nTRAINING")
print("-" * 50)

participation_history = []

for round_number in range(1, ROUNDS + 1):

    # Select 60% of clients randomly
    selected_ids = rng.choice(
        NUMBER_OF_CLIENTS,
        size=3,
        replace=False
    )

    participation_history.append(
        [int(client_id + 1) for client_id in selected_ids]
    )

    client_updates = []

    for client_id in selected_ids:

        X, y = clients[client_id]

        update = train_local_model(
            X,
            y,
            global_weights,
            global_bias,
            learning_rate=LEARNING_RATE,
            epochs=LOCAL_EPOCHS
        )

        client_updates.append(update)

    # Aggregate only participating clients
    aggregated = federated_averaging(client_updates)

    global_weights = aggregated["weights"]
    global_bias = aggregated["bias"]

    if round_number in [1, 5, 10, 20, 30, 40, 50]:

        accuracy, loss = calculate_metrics(
            global_weights,
            global_bias
        )

        print(
            f"Round {round_number:2d} | "
            f"Clients: {len(selected_ids)} | "
            f"Accuracy: {accuracy * 100:.2f}% | "
            f"Loss: {loss:.6f}"
        )

# Final evaluation
accuracy, loss = calculate_metrics(
    global_weights,
    global_bias
)

print("\n" + "=" * 65)
print("FINAL PARTIAL PARTICIPATION RESULTS")
print("=" * 65)

print(f"Validation accuracy: {accuracy * 100:.2f}%")
print(f"Validation loss: {loss:.6f}")

print("\nClient participation frequency")

for client_id in range(1, NUMBER_OF_CLIENTS + 1):

    count = sum(
        client_id in selected
        for selected in participation_history
    )

    print(f"Client {client_id}: {count} rounds")

# Save model and participation history
np.savez(
    "models/partial_participation_model.npz",
    weights=global_weights,
    bias=global_bias
)

np.save(
    "results/partial_participation_history.npy",
    np.array(participation_history)
)

print("\nModel and participation history saved.")
print("\nPARTIAL PARTICIPATION EXPERIMENT COMPLETED")
