
import numpy as np
import pandas as pd
import requests
from pathlib import Path


# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "data" / "test_dataset.csv"

SERVER_URL = "http://127.0.0.1:5000"


def sigmoid(z):

    z = np.clip(z, -500, 500)

    return 1 / (1 + np.exp(-z))


def evaluate_model():

    print("=" * 55)
    print("FEDERATEDLEARN MODEL EVALUATION")
    print("=" * 55)

    # Load independent test dataset
    data = pd.read_csv(DATA_PATH)

    X = data.drop(columns=["target"]).to_numpy(dtype=float)
    y = data["target"].to_numpy(dtype=int)

    print("\nTest records:", len(data))
    print("Input features:", X.shape[1])

    # Retrieve global model from central server
    response = requests.get(
    f"{SERVER_URL}/status",
    timeout=10
    )

    response.raise_for_status()

    server_status = response.json()
    global_model = server_status["global_model"]

    weights = np.asarray(
        global_model["weights"],
        dtype=float
    )

    bias = float(global_model["bias"])

    if weights.shape != (X.shape[1],):
        raise ValueError("Model and dataset feature dimensions do not match.")

    # Make predictions
    probabilities = sigmoid(
        np.dot(X, weights) + bias
    )

    predictions = (
    probabilities >= 0.5
        ).astype(int)

    print("\nPREDICTION PROBABILITY ANALYSIS")
    print("--------------------------------")
    print("Minimum probability:", np.min(probabilities))
    print("Maximum probability:", np.max(probabilities))
    print("Mean probability:", np.mean(probabilities))
    print("Predicted Class 0:", np.sum(predictions == 0))
    print("Predicted Class 1:", np.sum(predictions == 1))

    # Calculate confusion matrix values
    tp = int(np.sum((y == 1) & (predictions == 1)))
    tn = int(np.sum((y == 0) & (predictions == 0)))
    fp = int(np.sum((y == 0) & (predictions == 1)))
    fn = int(np.sum((y == 1) & (predictions == 0)))

    # Calculate evaluation metrics
    accuracy = (tp + tn) / len(y)

    precision = (
        tp / (tp + fp)
        if (tp + fp) > 0 else 0
    )

    recall = (
        tp / (tp + fn)
        if (tp + fn) > 0 else 0
    )

    f1_score = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0 else 0
    )

    # Binary cross-entropy loss
    probabilities = np.clip(
        probabilities,
        1e-15,
        1 - 1e-15
    )

    log_loss = -np.mean(
        y * np.log(probabilities)
        + (1 - y) * np.log(1 - probabilities)
    )

    # Display results
    print("\nGLOBAL MODEL")
    print("Federated round:", server_status["round"])   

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
    print(f"F1-score:  {f1_score * 100:.2f}%")
    print(f"Log loss:  {log_loss:.4f}")

    print("\nMODEL EVALUATION COMPLETED")


if __name__ == "__main__":
    evaluate_model()
