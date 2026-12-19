from flask import Flask, request, jsonify, render_template
from server.global_model import GlobalModel
from algorithms.fedavg import federated_averaging
import numpy as np


app = Flask(
    __name__,
    template_folder="../templates",
    static_folder="../static"
)


@app.route("/")
def home():
    return render_template("home.html")


@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")

@app.route("/performance")
def performance():
    return render_template("performance.html")

@app.route("/model")
def global_model_page():
    return render_template("global_model.html")

@app.route("/clients")
def clients_page():
    return render_template("clients.html")

@app.route("/experiments")
def experiments_page():
    return render_template("experiments.html")

@app.route("/communication")
def communication_page():
    return render_template("communication.html")

server = GlobalModel(number_of_features=11)

client_updates = {}
client_history = {}
last_round_clients = []

@app.route("/global-model", methods=["GET"])
def get_global_model():

    return jsonify(server.get_parameters())


@app.route("/client-update", methods=["POST"])
def receive_client_update():

    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify({"error": "Invalid JSON data"}), 400

    required = ["client_id", "weights", "bias", "samples"]

    if not all(key in data for key in required):
        return jsonify({"error": "Missing required fields"}), 400

    client_id = str(data["client_id"])

    if not client_id:
        return jsonify({"error": "Invalid client ID"}), 400

    try:
        weights = np.asarray(data["weights"], dtype=float)
        bias = float(data["bias"])
        samples = int(data["samples"])

        if weights.shape != server.weights.shape:
            raise ValueError("Invalid weight dimensions")

        if not np.all(np.isfinite(weights)) or not np.isfinite(bias):
            raise ValueError("Parameters must be finite")

        if samples <= 0:
            raise ValueError("Samples must be positive")

        client_updates[client_id] = {
            "weights": weights.tolist(),
            "bias": bias,
            "samples": samples
        }

        client_history[client_id] = {
          "client_id": client_id,
          "samples": samples,
         "features": len(weights),
            "status": "Update received"
        }

        return jsonify({
            "message": "Client update received",
            "client_id": client_id
        })

    except (ValueError, TypeError, OverflowError) as error:
        return jsonify({"error": str(error)}), 400



@app.route("/aggregate", methods=["POST"])
def aggregate_updates():

    if not client_updates:
        return jsonify({"error": "No client updates available"}), 400

    updates = list(client_updates.values())

    try:
        aggregated = federated_averaging(updates)

        server.update_parameters(
            aggregated["weights"],
            aggregated["bias"]
        )

        received_clients = len(client_updates)

        # Remember clients in the completed round
        last_round_clients.clear()
        last_round_clients.extend(client_updates.keys())

        # Update client history
        for client_id in last_round_clients:
            if client_id in client_history:
                client_history[client_id]["status"] = "Aggregated"

        # Clear pending updates
        client_updates.clear()

        return jsonify({
            "message": "Global model updated",
            "clients": received_clients,
            "round": server.round_number,
            "global_model": server.get_parameters()
        })

    except (ValueError, TypeError) as error:
        return jsonify({"error": str(error)}), 400

@app.route("/clients-data", methods=["GET"])
def clients_data():

    return jsonify({
        "total_clients": len(client_history),
        "pending_clients": len(client_updates),
        "last_round_clients": last_round_clients,
        "clients": list(client_history.values())
    })

@app.route("/status", methods=["GET"])
def server_status():

    return jsonify({
        "round": server.round_number,
        "connected_clients": len(client_updates),
        "global_model": server.get_parameters()
    })


if __name__ == "__main__":

    print("FEDERATEDLEARN CENTRAL SERVER")
    print("Starting server at http://127.0.0.1:5000")

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )
