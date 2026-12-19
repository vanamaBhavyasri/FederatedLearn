
import numpy as np
import pandas as pd

from algorithms.logistic_regression import LogisticRegression


def calculate_loss(y_true, probabilities):
    probabilities = np.clip(probabilities, 1e-10, 1 - 1e-10)

    return -np.mean(
        y_true * np.log(probabilities)
        + (1 - y_true) * np.log(1 - probabilities)
    )


def stratified_split(X, y, validation_ratio=0.2, seed=42):
    rng = np.random.default_rng(seed)

    train_indices = []
    validation_indices = []

    for class_value in np.unique(y):
        indices = np.where(y == class_value)[0]
        rng.shuffle(indices)

        split_point = int(len(indices) * (1 - validation_ratio))

        train_indices.extend(indices[:split_point])
        validation_indices.extend(indices[split_point:])

    rng.shuffle(train_indices)
    rng.shuffle(validation_indices)

    return (
        X[train_indices],
        X[validation_indices],
        y[train_indices],
        y[validation_indices]
    )


def main():

    print("=" * 60)
    print("FEDERATEDLEARN - VALIDATION EXPERIMENT")
    print("=" * 60)

    # Combine the five client training datasets
    client_data = []

    for client_number in range(1, 6):
        file_path = f"data/client_{client_number}_data.csv"
        client_data.append(pd.read_csv(file_path))

    dataset = pd.concat(client_data, ignore_index=True)

    X = dataset.drop(columns=["target"]).to_numpy(dtype=float)
    y = dataset["target"].to_numpy(dtype=int)

    # Split training data into training and validation sets
    X_train, X_val, y_train, y_val = stratified_split(X, y)

    print("\nDATA SPLIT")
    print("-" * 40)
    print("Training records:", len(X_train))
    print("Validation records:", len(X_val))

    learning_rates = [0.05, 0.1, 0.2, 0.5]
    epochs = 5000

    print("\nVALIDATION RESULTS")
    print("-" * 40)

    results = []

    for learning_rate in learning_rates:

        model = LogisticRegression(
            learning_rate=learning_rate,
            epochs=epochs
        )

        model.fit(X_train, y_train)

        probabilities = model.predict_proba(X_val)
        predictions = (probabilities >= 0.5).astype(int)

        accuracy = np.mean(predictions == y_val) * 100
        loss = calculate_loss(y_val, probabilities)

        predicted_zero = np.sum(predictions == 0)
        predicted_one = np.sum(predictions == 1)

        results.append({
            "learning_rate": learning_rate,
            "accuracy": accuracy,
            "loss": loss
        })

        print(f"\nLearning rate: {learning_rate}")
        print(f"Validation accuracy: {accuracy:.2f}%")
        print(f"Validation loss: {loss:.6f}")
        print("Predicted Class 0:", predicted_zero)
        print("Predicted Class 1:", predicted_one)

    best_result = min(results, key=lambda item: item["loss"])

    print("\n" + "=" * 60)
    print("BEST VALIDATION RESULT")
    print("=" * 60)
    print("Learning rate:", best_result["learning_rate"])
    print(f"Validation accuracy: {best_result['accuracy']:.2f}%")
    print(f"Validation loss: {best_result['loss']:.6f}")

    print("\nVALIDATION EXPERIMENT COMPLETED")


if __name__ == "__main__":
    main()
