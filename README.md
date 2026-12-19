
# FederatedLearn
### Privacy-Preserving Collaborative Machine Learning Platform

FederatedLearn is a web-based Federated Learning platform that enables multiple clients to collaboratively train a shared machine learning model without sharing their raw private datasets.

The platform demonstrates how distributed clients can independently train local models and securely contribute model updates to a central server using Federated Averaging (FedAvg).

---

## 🎯 Project Objective

The main objective of FederatedLearn is to develop a collaborative machine learning system that protects data privacy while allowing multiple clients to contribute to a common global model.

Instead of transferring raw datasets to a central server, each client performs local training and shares only model parameters or updates.

---

## 🚀 Key Features

- Federated Learning implementation.
- Multiple client management.
- Local model training.
- Centralized server coordination.
- Federated Averaging (FedAvg) algorithm.
- Global model aggregation.
- IID and Non-IID data distribution experiments.
- Model performance evaluation.
- Communication cost analysis.
- Training convergence analysis.
- Interactive web dashboard.
- Performance graphs and visualizations.
- Automated model evaluation.

---

## 🏗️ System Architecture

The platform consists of three main components:

### 1. Clients
- Each client maintains its own local dataset.
- Performs local model training.
- Generates model updates.
- Sends updates to the central server.

### 2. Central Server
- Receives client model updates.
- Performs Federated Averaging.
- Aggregates local model parameters.
- Updates the global model.

### 3. Global Model
- Maintains the aggregated model.
- Receives updates across communication rounds.
- Supports model evaluation and performance monitoring.

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming |
| Flask | Web application |
| HTML | Web page structure |
| CSS | User interface styling |
| JavaScript | Interactive functionality |
| NumPy | Numerical computations |
| Pandas | Dataset processing |
| Matplotlib | Data visualization |
| Scikit-learn | Dataset utilities, if applicable |

---

## 📂 Project Structure

```text
FederatedLearn/
│
├── algorithms/
│   ├── fedavg.py
│   └── logistic_regression.py
│
├── clients/
│   ├── client.py
│   ├── local_trainer.py
│   └── real_client_runner.py
│
├── data/
│   ├── client_1_data.csv
│   ├── client_2_data.csv
│   ├── client_3_data.csv
│   ├── client_4_data.csv
│   ├── client_5_data.csv
│   └── winequality_prepared.csv
│
├── experiments/
│   ├── convergence_experiment.py
│   ├── communication_cost_experiment.py
│   ├── centralized_baseline.py
│   └── performance_analysis.py
│
├── models/
├── results/
├── server/
├── static/
├── templates/
├── tests/
├── visualizations/
│
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/vanamaBhavyasri/FederatedLearn.git
```

### Step 2: Navigate to the Project

```bash
cd FederatedLearn
```

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 4: Activate Virtual Environment

For Windows PowerShell:

```powershell
.venv\Scripts\Activate
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the Application

Use the Flask entry-point file for your application:

```bash
python app.py
```

Open your browser and visit:

```text
http://127.0.0.1:5000
```

---

## 🧪 Experiments and Evaluation

The project includes experiments to study:

1. Federated model convergence.
2. IID vs Non-IID data distribution.
3. Communication cost.
4. Different federated training rounds.
5. Partial client participation.
6. Centralized vs Federated Learning.
7. Model performance and robustness.

---

## 🔐 Privacy and Security

FederatedLearn follows the federated learning approach:

- Raw client datasets remain with their respective clients.
- Clients perform local training.
- Model updates are shared for aggregation.
- A global model is created through collaborative learning.

Note: This implementation demonstrates federated learning principles. It does not automatically provide formal differential privacy or encrypted communication.

---

## 📊 Results and Visualizations

The project provides visualizations for:

- Model accuracy comparison.
- Training convergence.
- Execution time.
- Model performance comparison.
- Communication cost.

---

## 🎓 Project Information

**Project Name:** FederatedLearn

**Project Type:** Major Academic Project

**Domain:** Artificial Intelligence and Machine Learning

**Concept:** Federated Learning and Privacy-Preserving Machine Learning

**Developer:** Bhavya

---

## 🔮 Future Enhancements

- Integration of additional machine learning algorithms.
- Secure aggregation techniques.
- Differential privacy implementation.
- Real-world distributed client deployment.
- Support for larger datasets.
- Improved scalability and performance.

---

## 📄 License

This project is developed for academic and educational purposes.
