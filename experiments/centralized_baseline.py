
import numpy as np
import pandas as pd
from pathlib import Path

from algorithms.logistic_regression import LogisticRegression


PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"


def evaluate_metrics(y_true, predictions, probabilities):

    tp = int(np.sum((y_true == 1) & (predictions == 1)))
    tn = int(np.sum((y_true == 0) & (predictions == 0)))
    fp = int(np.sum((y_true == 0) & (predictions == 1)))
    fn = int(np.sum((y_true == 1) & (predictions == 0)))

    accuracy = (tp + tn) / len(y_true)

    precision = tp / (tp + fp) if (tp + fp) else 0
    recall = tp / (tp + fn) if (tp + fn) else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) else 0
    )

    probabilities = np.clip(
        probabilities, 1e-15, 1 - 1e-15
    )

    log_loss = -np.mean(
        y_true * np.log(probabilities)
        + (1 - y_true) * np.log(1 - probabilities)
    )

    print("\nCONFUSION MATRIX")
    print("----------------")
    print("                 Predicted 0   Predicted 1")
    print(f"Actual 0          {tn:8d}       {fp:8d}")
    print(f"Actual 1          {fn:8d}       {tp:8d}")

    print("\nPERFORMANCE METRICS")
    print("-------------------")
    print(f"Accuracy:  {accuracy * 100:.2f}%")
    print(f"Precision: {precision * 100:.2f}%")
    print(f"Recall:    {recall * 100:.2f}%")
    print(f"F1-score:  {f1 * 100:.2f}%")
    print(f"Log loss:  {log_loss:.4f}")


def run_centralized_baseline():

    print("=" * 55)
    print("FEDERATEDLEARN - CENTRALIZED BASELINE")
    print("=" * 55)

    # Load all five client training datasets
    client_datasets = []

    for i in range(1, 6):

        path = DATA_DIR / f"client_{i}_data.csv"

        if not path.exists():
            raise FileNotFoundError(path)

        client_datasets.append(pd.read_csv(path))

    train_data = pd.concat(
        client_datasets,
        ignore_index=True
    )

    # Load independent test dataset
    test_data = pd.read_csv(
        DATA_DIR / "test_dataset.csv"
    )

    X_train = train_data.drop(
        columns=["target"]
    ).to_numpy(dtype=float)

    y_train = train_data["target"].to_numpy(dtype=int)

    X_test = test_data.drop(
        columns=["target"]
    ).to_numpy(dtype=float)

    y_test = test_data["target"].to_numpy(dtype=int)

    print("\nTraining records:", len(X_train))
    print("Testing records:", len(X_test))
    print("Input features:", X_train.shape[1])

    # Train centralized Logistic Regression
    model = LogisticRegression(
        learning_rate=0.01,
        epochs=100
    )

    model.fit(X_train, y_train)

    # Evaluate on independent test data
    probabilities = model.predict_proba(X_test)
    predictions = model.predict(X_test)

    print("\nCENTRALIZED MODEL")
    print("-----------------")
    print("Training completed.")
    print("Predicted Class 0:", np.sum(predictions == 0))
    print("Predicted Class 1:", np.sum(predictions == 1))

    evaluate_metrics(
        y_test,
        predictions,
        probabilities
    )

    print("\nCENTRALIZED BASELINE COMPLETED")


if __name__ == "__main__":
    run_centralized_baseline()
