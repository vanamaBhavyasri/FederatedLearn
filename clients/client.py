
import requests
import numpy as np

from clients.local_trainer import train_local_model


class FederatedClient:

    def __init__(self, client_id, server_url, X, y):
        self.client_id = client_id
        self.server_url = server_url.rstrip("/")
        self.X = np.asarray(X, dtype=float)
        self.y = np.asarray(y, dtype=float)

    def train_and_send(self):

        # Request global model parameters
        response = requests.get(
            f"{self.server_url}/global-model",
            timeout=10
        )
        response.raise_for_status()

        global_parameters = response.json()

        # Train using local data
        update = train_local_model(
            self.X,
            self.y,
            global_parameters["weights"],
            global_parameters["bias"],
            learning_rate=0.01,
            epochs=100
        )

        # Send model update to server
        payload = {
            "client_id": self.client_id,
            "weights": update["weights"].tolist(),
            "bias": update["bias"],
            "samples": update["samples"]
        }

        response = requests.post(
            f"{self.server_url}/client-update",
            json=payload,
            timeout=10
        )

        response.raise_for_status()

        return response.json()
