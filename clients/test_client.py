
import numpy as np
from clients.client import FederatedClient

# Create sample data with 11 features
X = np.random.rand(100, 11)

# Create binary labels
y = (X[:, 0] + X[:, 1] > 1).astype(int)

# Create one federated client
client = FederatedClient(
    client_id="Client_1",
    server_url="http://127.0.0.1:5000",
    X=X,
    y=y
)

# Train locally and send update
result = client.train_and_send()

print("CLIENT TRAINING COMPLETED")
print(result)
