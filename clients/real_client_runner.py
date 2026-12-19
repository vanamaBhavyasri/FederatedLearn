
import pandas as pd
from pathlib import Path

from clients.client import FederatedClient


# Project data folder
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def run_real_client(client_number):

    client_id = f"Client_{client_number}"

    # Find this client's dataset
    dataset_path = DATA_DIR / f"client_{client_number}_data.csv"

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {dataset_path}"
        )

    # Load local dataset
    data = pd.read_csv(dataset_path)

    # Separate input features and target
    X = data.drop(columns=["target"]).to_numpy(dtype=float)
    y = data["target"].to_numpy(dtype=float)

    print(f"\n{client_id} DATA LOADED")
    print("Local records:", len(data))
    print("Features:", X.shape[1])

    # Create federated client
    client = FederatedClient(
        client_id=client_id,
        server_url="http://127.0.0.1:5000",
        X=X,
        y=y
    )

    # Train locally and send update
    result = client.train_and_send()

    print(f"{client_id} TRAINING COMPLETED")
    print(result)


if __name__ == "__main__":

    import sys

    if len(sys.argv) != 2:
        print("Usage: python -m clients.real_client_runner CLIENT_NUMBER")
    else:
        client_number = int(sys.argv[1])

        if client_number not in range(1, 6):
            raise ValueError("Client number must be between 1 and 5.")

        run_real_client(client_number)
