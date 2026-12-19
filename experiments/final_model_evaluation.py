
import numpy as np
import pandas as pd
from pathlib import Path


# ==========================================
# PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

TEST_FILE = DATA_DIR / "test_dataset.csv"

MODEL_FILES = {
    "IID": MODEL_DIR / "iid_global_model.npz",
    "Non-IID": MODEL_DIR / "non_iid_global_model.npz",
    "Partial Participation": MODEL_DIR / "partial_participation_model.npz"
}

RESULTS_DIR.mkdir(exist_ok=True)


# ==========================================
# LOAD TEST DATA
# ==========================================

def load_test_data():

    df = pd.read_csv(TEST_FILE)

    X_test = df.drop(columns=["target"]).to_numpy(dtype=float)
    y_test = df["target"].to_numpy(dtype=int)

    print("\nTEST DATA INFORMATION")
    print("---------------------")
    print("Records:", len(df))
    print("Features:", X_test.shape[1])
    print("Class distribution:")
    print(pd.Series(y_test).value_counts().sort_index())

    return X_test, y_test


# ==========================================
# PREDICTION
# ==========================================

def predict(weights, bias, X):

    logits = np.dot(X, weights) + bias
    logits = np.clip(logits, -500, 500)

    probabilities = 1 / (1 + np.exp(-logits))

    predictions = (probabilities >= 0.5).astype(int)

    return predictions, probabilities


# ==========================================
# CALCULATE METRICS
# ==========================================

def calculate_metrics(y_true, predictions, probabilities):

    tn = int(np.sum((y_true == 0) & (predictions == 0)))
    fp = int(np.sum((y_true == 0) & (predictions == 1)))
    fn = int(np.sum((y_true == 1) & (predictions == 0)))
    tp = int(np.sum((y_true == 1) & (predictions == 1)))

    accuracy = (tp + tn) / len(y_true)

    precision = tp / (tp + fp) if (tp + fp) else 0
    recall = tp / (tp + fn) if (tp + fn) else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) else 0
    )

    probabilities = np.clip(
        probabilities, 1e-12, 1 - 1e-12
    )

    loss = -np.mean(
        y_true * np.log(probabilities)
        + (1 - y_true) * np.log(1 - probabilities)
    )

    return {
        "accuracy": accuracy * 100,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "log_loss": loss,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    }


# ==========================================
# EVALUATE ONE MODEL
# ==========================================

def evaluate_model(model_name, model_path, X_test, y_test):

    with np.load(model_path) as saved_model:

        weights = saved_model["weights"]
        bias = float(saved_model["bias"])

    if weights.shape[0] != X_test.shape[1]:
        raise ValueError(
            f"{model_name}: Expected {X_test.shape[1]} weights, "
            f"but found {weights.shape[0]}."
        )

    predictions, probabilities = predict(
        weights, bias, X_test
    )

    metrics = calculate_metrics(
        y_test, predictions, probabilities
    )

    print("\n" + "=" * 55)
    print(model_name)
    print("=" * 55)

    print(f"Accuracy : {metrics['accuracy']:.2f}%")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall   : {metrics['recall']:.4f}")
    print(f"F1-score : {metrics['f1_score']:.4f}")
    print(f"Log loss : {metrics['log_loss']:.6f}")

    print("\nConfusion Matrix:")
    print("[[TN, FP],")
    print(" [FN, TP]]")
    print([
        [metrics["TN"], metrics["FP"]],
        [metrics["FN"], metrics["TP"]]
    ])

    metrics["model"] = model_name

    return metrics


# ==========================================
# MAIN
# ==========================================

def main():

    print("=" * 60)
    print("FEDERATEDLEARN - FINAL MODEL EVALUATION")
    print("=" * 60)

    X_test, y_test = load_test_data()

    all_results = []

    for model_name, model_path in MODEL_FILES.items():

        if not model_path.exists():
            print(f"\nSkipping {model_name}: model not found.")
            continue

        result = evaluate_model(
            model_name,
            model_path,
            X_test,
            y_test
        )

        all_results.append(result)

    if not all_results:
        print("\nNo models available for evaluation.")
        return

    results_df = pd.DataFrame(all_results)

    output_file = RESULTS_DIR / "final_evaluation_results.csv"

    results_df.to_csv(output_file, index=False)

    print("\n" + "=" * 60)
    print("FINAL MODEL COMPARISON")
    print("=" * 60)

    columns = [
        "model", "accuracy", "precision",
        "recall", "f1_score", "log_loss"
    ]

    print(results_df[columns].to_string(index=False))

    print("\nResults saved:", output_file)

    print("\nFINAL MODEL EVALUATION COMPLETED!")


if __name__ == "__main__":
    main()
