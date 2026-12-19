
import numpy as np
import pandas as pd

print("=" * 70)
print("FEDERATEDLEARN - COMMUNICATION COST ANALYSIS")
print("=" * 70)

# Experiment configuration
NUMBER_OF_CLIENTS = 5
NUMBER_OF_FEATURES = 11
ROUNDS = 50
PARTIAL_CLIENTS = 3

# Model parameter sizes
weights = np.zeros(NUMBER_OF_FEATURES, dtype=np.float64)
bias = np.float64(0.0)

# Calculate model update size
weights_bytes = weights.nbytes
bias_bytes = np.asarray(bias).nbytes

update_bytes = weights_bytes + bias_bytes

# Assume each client sends:
# 11 weights + 1 bias + 1 sample-count integer (64-bit)
sample_count_bytes = 8

payload_bytes = update_bytes + sample_count_bytes

print("\nMODEL INFORMATION")
print("-" * 50)

print("Number of weights:", NUMBER_OF_FEATURES)
print("Bias parameters: 1")
print("Weight size:", weights_bytes, "bytes")
print("Bias size:", bias_bytes, "bytes")
print("Model update size:", update_bytes, "bytes")
print("Estimated payload size:", payload_bytes, "bytes")

# Full participation communication
full_round_bytes = NUMBER_OF_CLIENTS * payload_bytes
full_total_bytes = ROUNDS * full_round_bytes

# Partial participation communication
partial_round_bytes = PARTIAL_CLIENTS * payload_bytes
partial_total_bytes = ROUNDS * partial_round_bytes

# Central server response:
# Assume server sends the 11 weights and bias to each participating client
global_model_bytes = update_bytes

full_download_bytes = (
    ROUNDS * NUMBER_OF_CLIENTS * global_model_bytes
)

partial_download_bytes = (
    ROUNDS * PARTIAL_CLIENTS * global_model_bytes
)

full_total_communication = (
    full_total_bytes + full_download_bytes
)

partial_total_communication = (
    partial_total_bytes + partial_download_bytes
)

print("\nFULL CLIENT PARTICIPATION")
print("-" * 50)

print("Clients per round:", NUMBER_OF_CLIENTS)
print("Upload per round:", full_round_bytes, "bytes")
print("Total upload:", full_total_bytes, "bytes")
print("Total download:", full_download_bytes, "bytes")
print("Total communication:", full_total_communication, "bytes")

print("\nPARTIAL CLIENT PARTICIPATION")
print("-" * 50)

print("Clients per round:", PARTIAL_CLIENTS)
print("Upload per round:", partial_round_bytes, "bytes")
print("Total upload:", partial_total_bytes, "bytes")
print("Total download:", partial_download_bytes, "bytes")
print("Total communication:", partial_total_communication, "bytes")

# Communication reduction
reduction = (
    (full_total_communication - partial_total_communication)
    / full_total_communication
) * 100

print("\nCOMMUNICATION COMPARISON")
print("-" * 50)

print(f"Full participation: {full_total_communication} bytes")
print(f"Partial participation: {partial_total_communication} bytes")
print(f"Communication reduction: {reduction:.2f}%")

# Save results
results = pd.DataFrame([
    {
        "Experiment": "Full Participation",
        "Clients Per Round": NUMBER_OF_CLIENTS,
        "Rounds": ROUNDS,
        "Upload Bytes": full_total_bytes,
        "Download Bytes": full_download_bytes,
        "Total Communication Bytes": full_total_communication
    },
    {
        "Experiment": "Partial Participation",
        "Clients Per Round": PARTIAL_CLIENTS,
        "Rounds": ROUNDS,
        "Upload Bytes": partial_total_bytes,
        "Download Bytes": partial_download_bytes,
        "Total Communication Bytes": partial_total_communication
    }
])

results.to_csv(
    "results/communication_cost_results.csv",
    index=False
)

print("\nResults saved to results/communication_cost_results.csv")
print("\nCOMMUNICATION COST ANALYSIS COMPLETED")
