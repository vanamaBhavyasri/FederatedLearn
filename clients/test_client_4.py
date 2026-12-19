
import numpy as np
from clients.client import FederatedClient

np.random.seed(44)

X = np.random.rand(180, 11)
y = (X[:, 0] + X[:, 1] > 1).astype(int)

client = FederatedClient(
    client_id="Client_4",
    server_url="http://127.0.0.1:5000",
    X=X,
    y=y
)

result = client.train_and_send()

print("CLIENT 4 TRAINING COMPLETED")
print(result)
