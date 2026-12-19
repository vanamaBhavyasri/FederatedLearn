
import numpy as np


def federated_averaging(client_updates):

    total_samples = sum(
        update["samples"] for update in client_updates
    )

    if total_samples <= 0:
        raise ValueError("Total samples must be positive.")

    global_weights = np.zeros_like(
        np.asarray(client_updates[0]["weights"], dtype=float)
    )

    global_bias = 0.0

    for update in client_updates:

        client_samples = update["samples"]

        if client_samples <= 0:
            raise ValueError("Client samples must be positive.")

        weight = client_samples / total_samples

        global_weights += (
            weight * np.asarray(update["weights"], dtype=float)
        )

        global_bias += weight * float(update["bias"])

    return {
        "weights": global_weights,
        "bias": global_bias
    }
