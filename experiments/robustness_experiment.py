
import numpy as np
import pandas as pd
from pathlib import Path

from clients.local_trainer import train_local_model
from algorithms.fedavg import federated_averaging


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"

CLIENT_COUNT = 5
ROUNDS = 50
LOCAL_EPOCHS = 30
LEARNING_RATE = 0.5

RANDOM_SEEDS = [11, 42, 77, 123, 2026]

RESULTS_DIR.mkdir(exist_ok=True)


# ==========================================
# LOAD ORIGINAL TRAINING DATA
# ==========================================

def load_training_data():

    frames = []

    for client_id in range(1, CLIENT_COUNT + 1):

        file_path = DATA_DIR / f"client_{client_id}_data.csv"

        df = pd.read_csv(file_path)
        frames.append(df)

    return pd.concat(frames, ignore_index=True)


# ==========================================
# STRATIFIED TRAIN / VALIDATION SPLIT
# ==========================================

def split_dataset(df, seed):

    rng = np.random.default_rng(seed)

    train_parts = []
    validation_parts = []

    for class_value in sorted(df["target"].unique()):

        class_data = df[df["target"] == class_value].copy()

        indices = rng.permutation(len(class_data))

        split_point = int(len(indices) * 0.8)

        train_indices = indices[:split_point]
        validation_indices = indices[split_point:]

        train_parts.append(class_data.iloc[train_indices])
        validation_parts.append(class_data.iloc[validation_indices])

    train_df = pd.concat(train_parts).sample(
        frac=1, random_state=seed
    ).reset_index(drop=True)

    validation_df = pd.concat(validation_parts).reset_index(drop=True)

    X_train = train_df.drop(columns=["target"]).to_numpy(dtype=float)
    y_train = train_df["target"].to_numpy(dtype=float)

    X_val = validation_df.drop(columns=["target"]).to_numpy(dtype=float)
    y_val = validation_df["target"].to_numpy(dtype=float)

    return X_train, y_train, X_val, y_val


# ==========================================
# CREATE IID CLIENTS
# ==========================================

def create_iid_clients(X, y, seed):

    rng = np.random.default_rng(seed)

    indices = rng.permutation(len(X))
    client_indices = np.array_split(indices, CLIENT_COUNT)

    clients = []

    for indices in client_indices:

        clients.append((X[indices], y[indices]))

    return clients


# ==========================================
# CREATE NON-IID CLIENTS
# ==========================================


def create_non_iid_clients(X, y, seed):

    rng = np.random.default_rng(seed)

    client_indices = [[] for _ in range(CLIENT_COUNT)]

    for class_value in [0, 1]:

        class_indices = np.where(y == class_value)[0]
        rng.shuffle(class_indices)

        proportions = rng.dirichlet(
            np.full(CLIENT_COUNT, 2.0)
        )

        counts = np.floor(
            proportions * len(class_indices)
        ).astype(int)

        remaining = len(class_indices) - counts.sum()

        for i in range(remaining):
            counts[i] += 1

        start = 0

        for client_id, count in enumerate(counts):

            selected = class_indices[start:start + count]

            client_indices[client_id].extend(
                selected.tolist()
            )

            start += count

    clients = []

    for indices in client_indices:

        indices = np.array(indices, dtype=int)
        rng.shuffle(indices)

        clients.append((X[indices], y[indices]))

    for client_id, (X_client, y_client) in enumerate(clients):

        if len(X_client) == 0:
            raise ValueError(
                f"Client {client_id + 1} has no records."
            )

    return clients


# ==========================================
# EVALUATE MODEL
# ==========================================

def evaluate_model(weights, bias, X, y):

    logits = np.dot(X, weights) + bias

    probabilities = 1 / (
        1 + np.exp(-np.clip(logits, -500, 500))
    )

    predictions = (probabilities >= 0.5).astype(int)

    accuracy = np.mean(predictions == y) * 100

    probabilities = np.clip(
        probabilities, 1e-12, 1 - 1e-12
    )

    loss = -np.mean(
        y * np.log(probabilities)
        + (1 - y) * np.log(1 - probabilities)
    )

    return accuracy, loss


# ==========================================
# RUN FEDERATED EXPERIMENT
# ==========================================

def run_federated_experiment(clients, X_val, y_val):

    weights = np.zeros(clients[0][0].shape[1])
    bias = 0.0

    for round_number in range(1, ROUNDS + 1):

        client_updates = []

        for X_client, y_client in clients:

            update = train_local_model(
                X_client,
                y_client,
                weights,
                bias,
                learning_rate=LEARNING_RATE,
                epochs=LOCAL_EPOCHS
            )

            client_updates.append(update)

        global_update = federated_averaging(client_updates)

        weights = global_update["weights"]
        bias = global_update["bias"]

    accuracy, loss = evaluate_model(
        weights, bias, X_val, y_val
    )

    return accuracy, loss


# ==========================================
# MAIN ROBUSTNESS EXPERIMENT
# ==========================================

def main():

    print("=" * 65)
    print("FEDERATEDLEARN - ROBUSTNESS EXPERIMENT")
    print("=" * 65)

    df = load_training_data()

    print("\nOriginal training records:", len(df))

    results = []

    for seed in RANDOM_SEEDS:

        print("\n" + "-" * 65)
        print("RANDOM SEED:", seed)
        print("-" * 65)

        X_train, y_train, X_val, y_val = split_dataset(
            df, seed
        )

        print("Training records:", len(X_train))
        print("Validation records:", len(X_val))

        # IID experiment
        iid_clients = create_iid_clients(
            X_train, y_train, seed
        )

        iid_accuracy, iid_loss = run_federated_experiment(
            iid_clients, X_val, y_val
        )

        print("\nIID Results")
        print(f"Accuracy: {iid_accuracy:.2f}%")
        print(f"Loss: {iid_loss:.6f}")

        results.append({
            "seed": seed,
            "experiment": "IID",
            "accuracy": iid_accuracy,
            "loss": iid_loss
        })

        # Non-IID experiment
        non_iid_clients = create_non_iid_clients(
            X_train, y_train, seed
        )

        non_iid_accuracy, non_iid_loss = run_federated_experiment(
            non_iid_clients, X_val, y_val
        )

        print("\nNon-IID Results")
        print(f"Accuracy: {non_iid_accuracy:.2f}%")
        print(f"Loss: {non_iid_loss:.6f}")

        results.append({
            "seed": seed,
            "experiment": "Non-IID",
            "accuracy": non_iid_accuracy,
            "loss": non_iid_loss
        })

    # ======================================
    # SAVE RESULTS
    # ======================================

    results_df = pd.DataFrame(results)

    results_path = RESULTS_DIR / "robustness_results.csv"

    results_df.to_csv(results_path, index=False)

    summary = results_df.groupby("experiment").agg(
        mean_accuracy=("accuracy", "mean"),
        std_accuracy=("accuracy", "std"),
        mean_loss=("loss", "mean"),
        std_loss=("loss", "std")
    ).reset_index()

    summary_path = RESULTS_DIR / "robustness_summary.csv"

    summary.to_csv(summary_path, index=False)

    print("\n" + "=" * 65)
    print("ROBUSTNESS SUMMARY")
    print("=" * 65)

    print(summary.to_string(index=False))

    print("\nDetailed results saved:", results_path)
    print("Summary saved:", summary_path)

    print("\nROBUSTNESS EXPERIMENT COMPLETED!")


if __name__ == "__main__":
    main()
