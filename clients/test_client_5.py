
import numpy as np
from clients.client import FederatedClient

np.random.seed(45)

X = np.random.rand(200, 11)
y = (X[:, 0] + X[:, 1] > 1).astype(int)

client = FederatedClient(
    client_id="Client_5",
    server_url="http://127.0.0.1:5000",
    X=X,
    y=y
)

result = client.train_and_send()

print("CLIENT 5 TRAINING COMPLETED")
print(result)
