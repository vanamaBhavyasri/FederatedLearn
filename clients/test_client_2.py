
import numpy as np
from clients.client import FederatedClient

# Generate separate local data for Client 2
np.random.seed(42)

X = np.random.rand(120, 11)
y = (X[:, 0] + X[:, 1] > 1).astype(int)

client = FederatedClient(
    client_id="Client_2",
    server_url="http://127.0.0.1:5000",
    X=X,
    y=y
)

result = client.train_and_send()

print("CLIENT 2 TRAINING COMPLETED")
print(result)
