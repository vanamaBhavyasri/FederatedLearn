
import pandas as pd
import numpy as np
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent

print("=" * 65)
print("FEDERATEDLEARN - CORRECT NON-IID DATA PARTITIONING")
print("=" * 65)

# Load the original training clients
client_files = [
    DATA_DIR / f"client_{i}_data.csv"
    for i in range(1, 6)
]

training_data = pd.concat(
    [pd.read_csv(file) for file in client_files],
    ignore_index=True
)

# Load the existing untouched test dataset
test_data = pd.read_csv(DATA_DIR / "test_dataset.csv")

# Split original training records into training and validation
rng = np.random.default_rng(42)

class_zero = training_data[training_data["target"] == 0].sample(
    frac=1, random_state=42
).reset_index(drop=True)

class_one = training_data[training_data["target"] == 1].sample(
    frac=1, random_state=43
).reset_index(drop=True)


def split_class(data):
    validation_count = round(len(data) * 0.20)
    validation = data.iloc[:validation_count].copy()
    train = data.iloc[validation_count:].copy()
    return train, validation


zero_train, zero_val = split_class(class_zero)
one_train, one_val = split_class(class_one)

train_data = pd.concat(
    [zero_train, one_train], ignore_index=True
).sample(frac=1, random_state=42).reset_index(drop=True)

validation_data = pd.concat(
    [zero_val, one_val], ignore_index=True
).sample(frac=1, random_state=42).reset_index(drop=True)

# Save the validation data separately
validation_data.to_csv(
    DATA_DIR / "non_iid_validation.csv", index=False
)

# Create five clients with different class proportions
client_sizes = [681, 681, 681, 681, 680]
class_zero_ratios = [0.65, 0.50, 0.37, 0.24]

zero_remaining = zero_train.copy()
one_remaining = one_train.copy()

print("\nCLIENT INFORMATION")
print("-" * 45)

for i, size in enumerate(client_sizes):

    if i < 4:
        zero_count = round(size * class_zero_ratios[i])
    else:
        zero_count = len(zero_remaining)

    one_count = size - zero_count

    client_zero = zero_remaining.iloc[:zero_count]
    client_one = one_remaining.iloc[:one_count]

    zero_remaining = zero_remaining.iloc[zero_count:]
    one_remaining = one_remaining.iloc[one_count:]

    client_data = pd.concat(
        [client_zero, client_one],
        ignore_index=True
    ).sample(frac=1, random_state=42 + i).reset_index(drop=True)

    client_data.to_csv(
        DATA_DIR / f"non_iid_client_{i + 1}.csv",
        index=False
    )

    print(
        f"Client {i + 1}: {len(client_data)} records | "
        f"Class 0: {(client_data['target'] == 0).sum()} | "
        f"Class 1: {(client_data['target'] == 1).sum()}"
    )

# Verify all training records were allocated
assert len(zero_remaining) == 0
assert len(one_remaining) == 0

print("\nDATASET SUMMARY")
print("-" * 45)
print("Original training records:", len(training_data))
print("Non-IID client training records:", len(train_data))
print("Validation records:", len(validation_data))
print("Test records:", len(test_data))
print("Total client records:", sum(client_sizes))

assert sum(client_sizes) == len(train_data)
assert len(validation_data) + len(train_data) == len(training_data)

print("\nNon-IID partitioning completed!")
