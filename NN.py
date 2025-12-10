import os
import polars as pl
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random

from os import getenv
from pathlib import Path
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression

# import seeds for reproducibility
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)


# === Helper to auto-save figures ===
def save_fig(fig_name, folder="IMAGES", dpi=300):
    """
    Save the current matplotlib/seaborn figure into IMAGES/ folder.

    Parameters:
    - fig_name: str, filename like "plot1.png"
    - folder: str, default "IMAGES"
    - dpi: int, resolution (default 300)
    """
    os.makedirs(folder, exist_ok=True)  # ensure folder exists
    path = os.path.join(folder, fig_name)
    plt.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Figure saved to {path}")


load_dotenv(".envrc")

ISLP_DATADIR = Path(
    getenv("ISLP_DATADIR") or ("/home/natal/ML/ALL CSV FILES - 2nd Edition")
)
# EXERCISE 7

Default = ISLP_DATADIR / "Default.csv"
default = pl.read_csv(Default, infer_schema_length=1000)

print(default.shape)
print(default.schema)

default = default.with_columns(
    [
        (pl.col("default") == "Yes").cast(pl.Int8).alias("default"),
        (pl.col("student") == "Yes").cast(pl.Int8).alias("student"),
    ]
)
print(default.dtypes)

X = default[["balance", "income", "student"]].to_numpy()
y = default["default"].to_numpy()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=1)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# numpy arrays to pytorch tensors
X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.float32).view(
    -1, 1
)  # Make sure it's a column vector
y_test_tensor = torch.tensor(y_test, dtype=torch.float32).view(-1, 1)


class NeuralNetwork(nn.Module):
    def __init__(self):
        super(NeuralNetwork, self).__init__()
        # Define a single hidden layer with 10 units
        self.hidden_layer = nn.Linear(3, 10)  # 3 features to 10 hidden units
        self.dropout = nn.Dropout(p=0.2)  # Dropout regularization
        self.output_layer = nn.Linear(
            10, 1
        )  # 10 hidden units to 1 output unit (binary classification)
        self.sigmoid = nn.Sigmoid()  # Sigmoid activation for binary classification

    def forward(self, x):
        x = torch.relu(self.hidden_layer(x))  # Apply ReLU activation on hidden layer
        x = self.dropout(x)  # Apply dropout
        x = self.sigmoid(
            self.output_layer(x)
        )  # Apply sigmoid activation on output layer
        return x


# initialization
model_nn = NeuralNetwork()
loss_function = nn.BCELoss()
optimizer = optim.Adam(model_nn.parameters(), lr=0.001)  # optimizer for training

# training
num_epochs = 50
for epoch in range(num_epochs):
    model_nn.train()
    optimizer.zero_grad()
    y_pred = model_nn(X_train_tensor)
    loss = loss_function(y_pred, y_train_tensor)
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 10 == 0:
        print(f"Epoch [{epoch + 1}/{num_epochs}], Loss: {loss.item():.4f}")
        y_pred_val = model_nn(X_test_tensor)
        val_loss = loss_function(y_pred_val, y_test_tensor)
        print(
            f"Validation Loss at Epoch [{epoch + 1}/{num_epochs}]: {val_loss.item():.4f}"
        )

# Evaluation
model_nn.eval()  # Set the model to evaluation mode
with torch.no_grad():
    y_pred_test = model_nn(X_test_tensor)
    y_pred_test = y_pred_test.round()  # Round to get binary predictions (0 or 1)

accuracy_nn = accuracy_score(y_test_tensor.numpy(), y_pred_test.numpy())
print(f"Neural Network Test Accuracy: {accuracy_nn:.4f}")

# logistic regression
model_lr = LogisticRegression(max_iter=1000)
model_lr.fit(X_train, y_train)

y_pred_lr = model_lr.predict(X_test)
accuracy_lr = accuracy_score(y_test, y_pred_lr)
print(f"Logistic Regression Test Accuracy: {accuracy_lr:.4f}")

# Plot comparison
models = ["Neural Network", "Logistic Regression"]
accuracies = [accuracy_nn, accuracy_lr]

plt.bar(models, accuracies, color=["blue", "green"])
plt.ylabel("Accuracy")
plt.title("Comparison of Neural Network and Logistic Regression Performance")
save_fig("log_vs_NN.png")
