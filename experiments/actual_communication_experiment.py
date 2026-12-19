
import json
import numpy as np
import requests
import pandas as pd

from clients.local_trainer import train_local_model

SERVER_URL = "http://127.0.0.1:5000"
CLIENTS = 5
ROUNDS = 5
LOCAL_EPOCHS = 5
LEARNING_RATE = 0.5

print("=" * 70)
print("FEDERATEDLEARN - ACTUAL HTTP COMMUNICATION MEASUREMENT")
print("=" * 70)

# Load the existing training data
client_data = []

for i in range(1, CLIENTS + 1):

    data = pd.read_csv(f"data/client_{i}_data.csv")

    X = data.drop(columns=["target"]).to_numpy(dtype=float)
    y = data["target"].to_numpy(dtype=float)

    client_data.append((X, y))

# Check server connection
try:
    response = requests.get(
        f"{SERVER_URL}/status",
        timeout=5
    )
    response.raise_for_status()

except requests.RequestException as error:
    print("\nCannot connect to the Flask server.")
    print("Start it using: python -m server.central_server")
    raise SystemExit(error)

# Track communication
communication_records = []

print("\nSTARTING HTTP COMMUNICATION TEST")
print("-" * 55)

for round_number in range(1, ROUNDS + 1):

    for client_index, (X, y) in enumerate(client_data, start=1):

        # Download global model
        get_response = requests.get(
            f"{SERVER_URL}/global-model",
            timeout=10
        )
        get_response.raise_for_status()

        download_bytes = len(get_response.content)

        global_parameters = get_response.json()

        # Train locally
        update = train_local_model(
            X,
            y,
            global_parameters["weights"],
            global_parameters["bias"],
            learning_rate=LEARNING_RATE,
            epochs=LOCAL_EPOCHS
        )

        payload = {
            "client_id": client_index,
            "weights": update["weights"].tolist(),
            "bias": update["bias"],
            "samples": update["samples"]
        }

        # Measure actual serialized JSON request body
        request_body = json.dumps(
            payload,
            separators=(",", ":")
        ).encode("utf-8")

        post_response = requests.post(
            f"{SERVER_URL}/client-update",
            json=payload,
            timeout=10
        )
        post_response.raise_for_status()

        upload_bytes = len(request_body)
        response_bytes = len(post_response.content)

        communication_records.append({
            "Round": round_number,
            "Client": client_index,
            "Download Bytes": download_bytes,
            "Upload Bytes": upload_bytes,
            "Response Bytes": response_bytes,
            "Total Bytes": (
                download_bytes + upload_bytes + response_bytes
            )
        })

    # Aggregate after all clients have submitted updates
    aggregate_response = requests.post(
        f"{SERVER_URL}/aggregate",
        timeout=10
    )
    aggregate_response.raise_for_status()

    print(
        f"Round {round_number}: "
        f"{CLIENTS} clients completed and aggregation succeeded."
    )

# Summarize measured HTTP body sizes
results = pd.DataFrame(communication_records)

total_download = results["Download Bytes"].sum()
total_upload = results["Upload Bytes"].sum()
total_response = results["Response Bytes"].sum()
total_communication = results["Total Bytes"].sum()

print("\n" + "=" * 70)
print("ACTUAL HTTP COMMUNICATION RESULTS")
print("=" * 70)

print("Total client requests:", len(results))
print("Total download body:", total_download, "bytes")
print("Total upload body:", total_upload, "bytes")
print("Total response body:", total_response, "bytes")
print("Total measured HTTP body bytes:", total_communication, "bytes")

print("\nAVERAGE PER CLIENT ROUND")
print("-" * 45)

print(
    "Average download:",
    round(results["Download Bytes"].mean(), 2),
    "bytes"
)

print(
    "Average upload:",
    round(results["Upload Bytes"].mean(), 2),
    "bytes"
)

print(
    "Average response:",
    round(results["Response Bytes"].mean(), 2),
    "bytes"
)

# Save detailed measurements
results.to_csv(
    "results/actual_communication_details.csv",
    index=False
)

summary = pd.DataFrame([{
    "Rounds": ROUNDS,
    "Clients": CLIENTS,
    "Download Bytes": total_download,
    "Upload Bytes": total_upload,
    "Response Bytes": total_response,
    "Total HTTP Body Bytes": total_communication
}])

summary.to_csv(
    "results/actual_communication_summary.csv",
    index=False
)

print("\nResults saved:")
print("results/actual_communication_details.csv")
print("results/actual_communication_summary.csv")

print("\nACTUAL COMMUNICATION EXPERIMENT COMPLETED")
