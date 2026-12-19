
import pandas as pd
import numpy as np
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent

NUMBER_OF_CLIENTS = 5
RANDOM_SEED = 42
TEST_SIZE = 0.20


def partition_dataset():

    print("FEDERATEDLEARN DATA PARTITIONING")
    print("--------------------------------")

    # Load raw dataset
    data = pd.read_csv(
        DATA_DIR / "winequality_prepared.csv"
    )

    # Separate features and target
    X = data.drop(columns=["target"])
    y = data["target"]

    # Stratified train-test split without Scikit-learn
    rng = np.random.default_rng(RANDOM_SEED)

    train_indices = []
    test_indices = []

    for class_value in sorted(y.unique()):

        class_indices = np.where(
            y.to_numpy() == class_value
        )[0]

        rng.shuffle(class_indices)

        test_count = round(
            len(class_indices) * TEST_SIZE
        )

        test_indices.extend(
            class_indices[:test_count]
        )

        train_indices.extend(
            class_indices[test_count:]
        )

    rng.shuffle(train_indices)
    rng.shuffle(test_indices)

    # Split records
    X_train = X.iloc[train_indices].copy()
    X_test = X.iloc[test_indices].copy()

    y_train = y.iloc[train_indices].copy()
    y_test = y.iloc[test_indices].copy()

    # Calculate scaling values using training data only
    minimum = X_train.min()
    maximum = X_train.max()

    feature_range = maximum - minimum
    feature_range = feature_range.replace(0, 1)

    # Apply training-based scaling to both datasets
    X_train = (X_train - minimum) / feature_range
    X_test = (X_test - minimum) / feature_range

    # Combine features and target
    train_data = X_train.copy()
    train_data["target"] = y_train.to_numpy()

    test_data = X_test.copy()
    test_data["target"] = y_test.to_numpy()

    # Save independent test dataset
    test_data.to_csv(
        DATA_DIR / "test_dataset.csv",
        index=False
    )

    # Divide training data among five clients
    boundaries = np.linspace(
        0,
        len(train_data),
        NUMBER_OF_CLIENTS + 1,
        dtype=int
    )

    for i in range(NUMBER_OF_CLIENTS):

        start = boundaries[i]
        end = boundaries[i + 1]

        client_data = train_data.iloc[start:end].copy()

        client_data.to_csv(
            DATA_DIR / f"client_{i + 1}_data.csv",
            index=False
        )

        print(
            f"Client {i + 1}: "
            f"{len(client_data)} training records"
        )

    print("\nPARTITIONING COMPLETED")
    print("Training records:", len(train_data))
    print("Testing records:", len(test_data))
    print("Total records:", len(train_data) + len(test_data))

    print("\nTest dataset saved successfully.")


if __name__ == "__main__":
    partition_dataset()
