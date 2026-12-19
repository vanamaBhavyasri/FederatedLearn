
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

RESULTS_DIR = BASE_DIR / "results"
GRAPH_DIR = BASE_DIR / "visualizations" / "graphs"

GRAPH_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# LOAD EXPERIMENT RESULTS
# ==========================================

def load_results():

    summary_file = RESULTS_DIR / "performance_summary.csv"
    rounds_file = RESULTS_DIR / "performance_round_details.csv"
    evaluation_file = RESULTS_DIR / "final_evaluation_results.csv"

    summary = pd.read_csv(summary_file)
    rounds = pd.read_csv(rounds_file)
    evaluation = pd.read_csv(evaluation_file)

    return summary, rounds, evaluation


# ==========================================
# GRAPH 1: ACCURACY COMPARISON
# ==========================================

def accuracy_comparison(summary):

    plt.figure(figsize=(9, 5))

    plt.bar(
        summary["local_epochs"].astype(str),
        summary["final_accuracy"]
    )

    plt.title("Accuracy Comparison - Local Epochs")
    plt.xlabel("Local Epochs")
    plt.ylabel("Accuracy (%)")
    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    plt.savefig(GRAPH_DIR / "accuracy_comparison.png", dpi=300)
    plt.close()


# ==========================================
# GRAPH 2: CONVERGENCE
# ==========================================

def convergence_graph(rounds):

    plt.figure(figsize=(10, 5))

    for epoch in sorted(rounds["local_epochs"].unique()):

        data = rounds[
            rounds["local_epochs"] == epoch
        ]

        plt.plot(
            data["round"],
            data["accuracy"],
            marker="o",
            label=f"{epoch} Local Epochs"
        )

    plt.title("Federated Learning Convergence")
    plt.xlabel("Federated Rounds")
    plt.ylabel("Validation Accuracy (%)")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(GRAPH_DIR / "convergence_graph.png", dpi=300)
    plt.close()


# ==========================================
# GRAPH 3: TRAINING VS AGGREGATION TIME
# ==========================================

def execution_time_graph(summary):

    plt.figure(figsize=(9, 5))

    plt.bar(
        summary["local_epochs"].astype(str),
        summary["total_client_training_time"],
        label="Client Training"
    )

    plt.bar(
        summary["local_epochs"].astype(str),
        summary["total_aggregation_time"],
        bottom=summary["total_client_training_time"],
        label="Server Aggregation"
    )

    plt.title("Training and Aggregation Time")
    plt.xlabel("Local Epochs")
    plt.ylabel("Measured Time (seconds)")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    plt.savefig(GRAPH_DIR / "execution_time.png", dpi=300)
    plt.close()


# ==========================================
# GRAPH 4: IID VS NON-IID
# ==========================================
def iid_comparison(evaluation):

    plt.figure(figsize=(10, 5))

    metrics = ["accuracy", "precision", "recall", "f1_score"]
    models = evaluation["model"].tolist()

    for metric in metrics:

        plt.plot(
            models,
            evaluation[metric] * 100,
            marker="o",
            label=metric.replace("_", " ").title()
        )

    plt.title("IID vs Non-IID vs Partial Participation")
    plt.xlabel("Model Configuration")
    plt.ylabel("Score (%)")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(GRAPH_DIR / "model_comparison.png", dpi=300)
    plt.close()
# ==========================================
# MAIN
# ==========================================

def main():

    print("=" * 60)
    print("FEDERATEDLEARN - PERFORMANCE VISUALIZATION")
    print("=" * 60)

    summary, rounds, evaluation = load_results()

    accuracy_comparison(summary)

    print("Accuracy comparison generated.")

    convergence_graph(rounds)

    print("Convergence graph generated.")

    execution_time_graph(summary)

    print("Execution time graph generated.")

    iid_comparison(evaluation)

    print("Model comparison generated.")

    print("\nAll graphs saved in:")
    print(GRAPH_DIR)

    print("\nVISUALIZATION COMPLETED!")


if __name__ == "__main__":
    main()
