
import numpy as np
import pandas as pd

from clients.local_trainer import train_local_model
from algorithms.fedavg import federated_averaging

print("=" * 70)
print("FEDERATEDLEARN - IID vs NON-IID COMPARISON")
print("=" * 70)

# Experiment configuration
CLIENTS = 5
ROUNDS = 50
LOCAL_EPOCHS = 30
LEARNING_RATE = 0.5
FEATURES = 11
SEED = 42

# Load original training records only
files = [
    f"data/client_{i}_data.csv"
    for i in range(1, CLIENTS + 1)
]

data = pd.concat(
    [pd.read_csv(file) for file in files],
    ignore_index=True
)

print("\nTOTAL TRAINING RECORDS:", len(data))

# Create one common stratified training/validation split
rng = np.random.default_rng(SEED)

train_parts = []
validation_parts = []

for class_value in [0, 1]:

    class_data = data[
        data["target"] == class_value
    ].sample(frac=1, random_state=SEED + class_value).reset_index(drop=True)

    validation_count = round(len(class_data) * 0.20)

    validation_parts.append(
        class_data.iloc[:validation_count]
    )

    train_parts.append(
        class_data.iloc[validation_count:]
    )

train_data = pd.concat(
    train_parts, ignore_index=True
).sample(frac=1, random_state=SEED).reset_index(drop=True)

validation_data = pd.concat(
    validation_parts, ignore_index=True
).sample(frac=1, random_state=SEED).reset_index(drop=True)

X_train = train_data.drop(columns=["target"]).to_numpy(dtype=float)
y_train = train_data["target"].to_numpy(dtype=float)

X_val = validation_data.drop(columns=["target"]).to_numpy(dtype=float)
y_val = validation_data["target"].to_numpy(dtype=int)

print("Training records:", len(X_train))
print("Validation records:", len(X_val))

# Create IID clients by randomly distributing training records
iid_indices = rng.permutation(len(X_train))
iid_partitions = np.array_split(iid_indices, CLIENTS)

iid_clients = []

for indices in iid_partitions:
    iid_clients.append(
        (X_train[indices], y_train[indices])
    )

# Create Non-IID clients with different class proportions
zero_indices = np.where(y_train == 0)[0]
one_indices = np.where(y_train == 1)[0]

rng.shuffle(zero_indices)
rng.shuffle(one_indices)

client_sizes = [681, 681, 681, 681, 680]
class_zero_ratios = [0.65, 0.50, 0.37, 0.24]

zero_position = 0
one_position = 0

non_iid_clients = []

for i, size in enumerate(client_sizes):

    if i < 4:
        zero_count = round(size * class_zero_ratios[i])
    else:
        zero_count = len(zero_indices) - zero_position

    one_count = size - zero_count

    client_zero = zero_indices[
        zero_position:zero_position + zero_count
    ]

    client_one = one_indices[
        one_position:one_position + one_count
    ]

    zero_position += zero_count
    one_position += one_count

    indices = np.concatenate([client_zero, client_one])
    rng.shuffle(indices)

    non_iid_clients.append(
        (X_train[indices], y_train[indices])
    )

assert zero_position == len(zero_indices)
assert one_position == len(one_indices)

# Display client distributions
print("\nIID CLIENT DISTRIBUTION")
print("-" * 50)

for i, (X, y) in enumerate(iid_clients, 1):
    print(
        f"Client {i}: {len(X)} records | "
        f"Class 0: {int((y == 0).sum())} | "
        f"Class 1: {int((y == 1).sum())}"
    )

print("\nNON-IID CLIENT DISTRIBUTION")
print("-" * 50)

for i, (X, y) in enumerate(non_iid_clients, 1):
    print(
        f"Client {i}: {len(X)} records | "
        f"Class 0: {int((y == 0).sum())} | "
        f"Class 1: {int((y == 1).sum())}"
    )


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


def run_federated_experiment(clients, experiment_name):

    weights = np.zeros(FEATURES)
    bias = 0.0

    print(f"\nTRAINING {experiment_name}")
    print("-" * 50)

    for round_number in range(1, ROUNDS + 1):

        updates = []

        for X, y in clients:

            update = train_local_model(
                X,
                y,
                weights,
                bias,
                learning_rate=LEARNING_RATE,
                epochs=LOCAL_EPOCHS
            )

            updates.append(update)

        aggregated = federated_averaging(updates)

        weights = aggregated["weights"]
        bias = aggregated["bias"]

        if round_number in [1, 10, 20, 30, 40, 50]:

            accuracy, loss = calculate_metrics(weights, bias)

            print(
                f"Round {round_number:2d} | "
                f"Accuracy: {accuracy * 100:.2f}% | "
                f"Loss: {loss:.6f}"
            )

    accuracy, loss = calculate_metrics(weights, bias)

    np.savez(
        f"models/{experiment_name.lower()}_global_model.npz",
        weights=weights,
        bias=bias
    )

    return accuracy, loss


# Run both experiments with identical settings
iid_accuracy, iid_loss = run_federated_experiment(
    iid_clients, "IID"
)

non_iid_accuracy, non_iid_loss = run_federated_experiment(
    non_iid_clients, "NON_IID"
)

# Final comparison
print("\n" + "=" * 70)
print("FINAL IID vs NON-IID COMPARISON")
print("=" * 70)

print(f"IID Accuracy:     {iid_accuracy * 100:.2f}%")
print(f"Non-IID Accuracy: {non_iid_accuracy * 100:.2f}%")

print(f"IID Loss:         {iid_loss:.6f}")
print(f"Non-IID Loss:     {non_iid_loss:.6f}")

difference = (iid_accuracy - non_iid_accuracy) * 100

print(f"\nAccuracy difference (IID - Non-IID): {difference:.2f} percentage points")

print("\nBoth experiments used:")
print("Same training records")
print("Same validation records")
print("Same number of clients")
print("Same learning rate")
print("Same local epochs")
print("Same federated rounds")

print("\nIID vs Non-IID experiment completed!")
