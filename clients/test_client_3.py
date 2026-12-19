
import numpy as np
from clients.client import FederatedClient

# Generate separate local data for Client 3
np.random.seed(43)

X = np.random.rand(150, 11)
y = (X[:, 0] + X[:, 1] > 1).astype(int)

client = FederatedClient(
    client_id="Client_3",
    server_url="http://127.0.0.1:5000",
    X=X,
    y=y
)

result = client.train_and_send()

print("CLIENT 3 TRAINING COMPLETED")
print(result)
