import unittest
import numpy as np

from server.central_server import (
    app,
    server,
    client_updates
)


class CentralServerTest(unittest.TestCase):

    def setUp(self):

        self.client = app.test_client()

        # Reset server state before every test
        server.weights = np.zeros(11)
        server.bias = 0.0
        server.round_number = 0

        client_updates.clear()

    def test_get_global_model(self):

        response = self.client.get("/global-model")

        self.assertEqual(response.status_code, 200)

        data = response.get_json()

        self.assertIn("weights", data)
        self.assertIn("bias", data)

        self.assertEqual(len(data["weights"]), 11)

    def test_get_status(self):

        response = self.client.get("/status")

        self.assertEqual(response.status_code, 200)

        data = response.get_json()

        self.assertEqual(data["round"], 0)
        self.assertEqual(data["connected_clients"], 0)

    def test_receive_client_update(self):

        payload = {
            "client_id": "client_1",
            "weights": [0.5] * 11,
            "bias": 0.2,
            "samples": 100
        }

        response = self.client.post(
            "/client-update",
            json=payload
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(client_updates), 1)

    def test_missing_fields(self):

        response = self.client.post(
            "/client-update",
            json={"client_id": "client_1"}
        )

        self.assertEqual(response.status_code, 400)

    def test_invalid_weight_dimensions(self):

        payload = {
            "client_id": "client_1",
            "weights": [0.5, 0.2],
            "bias": 0.1,
            "samples": 100
        }

        response = self.client.post(
            "/client-update",
            json=payload
        )

        self.assertEqual(response.status_code, 400)

    def test_zero_samples(self):

        payload = {
            "client_id": "client_1",
            "weights": [0.5] * 11,
            "bias": 0.1,
            "samples": 0
        }

        response = self.client.post(
            "/client-update",
            json=payload
        )

        self.assertEqual(response.status_code, 400)

    def test_aggregate_without_updates(self):

        response = self.client.post("/aggregate")

        self.assertEqual(response.status_code, 400)

    def test_successful_aggregation(self):

        for client_number in range(1, 6):

            payload = {
                "client_id": f"client_{client_number}",
                "weights": [float(client_number)] * 11,
                "bias": float(client_number) / 10,
                "samples": 100
            }

            response = self.client.post(
                "/client-update",
                json=payload
            )

            self.assertEqual(response.status_code, 200)

        response = self.client.post("/aggregate")

        self.assertEqual(response.status_code, 200)

        data = response.get_json()

        self.assertEqual(data["clients"], 5)
        self.assertEqual(data["round"], 1)
        self.assertEqual(len(client_updates), 0)


if __name__ == "__main__":

    unittest.main(verbosity=2)
