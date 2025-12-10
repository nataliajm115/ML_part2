import torch
import torch.nn as nn
import numpy as np
import random
import matplotlib.pyplot as plt
import os

from ISLP import load_data
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from torch.optim import RMSprop
from pytorch_lightning import Trainer
from ISLP.torch.imdb import load_tensor
from ISLP.torch import SimpleDataModule, SimpleModule, ErrorTracker


# seeds for reproducibility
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


# EXERCISE 12
df = load_data("NYSE")
print(df.head())

numeric_features = ["DJ_return", "log_volume", "log_volatility"]
categorical_features = ["day_of_week"]

X = df[numeric_features + categorical_features]
y = df["DJ_return"]

# scaling
scaler = StandardScaler()
X.loc[:, numeric_features] = scaler.fit_transform(X[numeric_features])

# one-hot encoding
encoder = OneHotEncoder(sparse_output=False)
day_of_week_encoded = encoder.fit_transform(X[["day_of_week"]])

# Combine the numeric and encoded categorical features
X_processed = np.hstack([X[numeric_features].values, day_of_week_encoded])

# Convert to PyTorch tensors
X_tensor = torch.tensor(X_processed, dtype=torch.float32)
y_tensor = torch.tensor(y.values, dtype=torch.float32).view(
    -1, 1
)  # Make y 2D (for RNN)


class RNNModel(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(RNNModel, self).__init__()
        self.rnn = nn.RNN(
            input_size=input_size, hidden_size=hidden_size, batch_first=True
        )
        self.fc = nn.Linear(hidden_size, output_size)  # Output layer

    def forward(self, x):
        rnn_out, _ = self.rnn(x)  # Forward pass through the RNN layer
        out = self.fc(rnn_out[:, -1, :])  # Take the last output (for time series)
        return out


# Reshape data for RNN (add sequence dimension)
X_tensor = X_tensor.unsqueeze(
    1
)  # Add an extra dimension for time step (sequence length = 1)

X_train, X_val, y_train, y_val = train_test_split(
    X_tensor, y_tensor, test_size=0.2, random_state=42
)

input_size = X_train.shape[2]  # Number of features (input size)
hidden_size = 64  # Number of hidden units
output_size = 1

model = RNNModel(input_size, hidden_size, output_size)
criterion = nn.MSELoss()  # Mean Squared Error for regression
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# training
train_losses = []
val_losses = []

num_epochs = 100
for epoch in range(num_epochs):
    model.train()  # Set model to training mode
    optimizer.zero_grad()  # Zero the gradients

    # Forward pass for training data
    y_pred_train = model(X_train)
    train_loss = criterion(y_pred_train, y_train)  # Calculate training loss

    # Backward pass and optimization
    train_loss.backward()
    optimizer.step()

    # Forward pass for validation data
    model.eval()  # Set model to evaluation mode
    with torch.no_grad():  # No need to track gradients for validation
        y_pred_val = model(X_val)
        val_loss = criterion(y_pred_val, y_val)  # Calculate validation loss

    train_losses.append(train_loss.item())
    val_losses.append(val_loss.item())

    # Print the loss every 10 epochs
    if (epoch + 1) % 10 == 0:
        print(
            f"Epoch [{epoch + 1}/{num_epochs}], "
            f"Training Loss: {train_loss.item():.4f}, "
            f"Validation Loss: {val_loss.item():.4f}"
        )

# evaluation
model.eval()  # Set the model to evaluation mode

with torch.no_grad():
    # Training R² score
    y_pred_train = model(X_train)
    y_pred_train_np = y_pred_train.numpy()
    y_train_np = y_train.numpy()
    train_r2 = r2_score(y_train_np, y_pred_train_np)

    # Validation R² score
    y_pred_val = model(X_val)
    y_pred_val_np = y_pred_val.numpy()
    y_val_np = y_val.numpy()
    val_r2 = r2_score(y_val_np, y_pred_val_np)

    print(f"Training R²: {train_r2:.4f}")
    print(f"Validation R²: {val_r2:.4f}")

# After training loop ends, plot the losses
plt.figure(figsize=(10, 6))
plt.plot(range(1, num_epochs + 1), train_losses, label="Training Loss", color="blue")
plt.plot(range(1, num_epochs + 1), val_losses, label="Validation Loss", color="green")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Training and Validation Loss over Epochs")
plt.legend()
save_fig("epocheval.png")

# EXERCISE 13
(imdb_train, imdb_test) = load_tensor(root="data/IMDB")

imdb_dm = SimpleDataModule(
    imdb_train, imdb_test, validation=2000, batch_size=512, num_workers=4
)


class IMDBModel(nn.Module):
    def __init__(self, input_size, hidden_units=16, dropout=0.0):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_size, hidden_units),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_units, hidden_units),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_units, 1),
        )

    def forward(self, x):
        return torch.flatten(self.model(x))


def train_and_test(hidden_units, dropout):
    print(f"\nTraining model: {hidden_units} units, dropout={dropout}")

    input_size = imdb_train.tensors[0].size()[1]
    model = IMDBModel(input_size, hidden_units, dropout)

    optimizer = RMSprop(model.parameters(), lr=0.001)
    module = SimpleModule.binary_classification(model, optimizer=optimizer)

    trainer = Trainer(
        deterministic=True, max_epochs=30, callbacks=[ErrorTracker()], logger=False
    )

    trainer.fit(module, datamodule=imdb_dm)
    test_results = trainer.test(module, datamodule=imdb_dm)[0]
    accuracy = test_results["test_accuracy"]

    print(f"Test Accuracy = {accuracy:.4f}")
    return accuracy


# train model and evaluation
results = {}

# No dropout
results["32 units"] = train_and_test(32, 0.0)
results["64 units"] = train_and_test(64, 0.0)

# With dropout
results["32 units + dropout"] = train_and_test(32, 0.3)
results["64 units + dropout"] = train_and_test(64, 0.3)

print(results)

# Plot the results
labels = list(results.keys())
accuracies = list(results.values())

plt.figure(figsize=(10, 6))
plt.bar(labels, accuracies, color=["blue", "green", "red", "purple"])

# Adding labels and title
plt.xlabel("Model Configuration")
plt.ylabel("Test Accuracy")
plt.title("Comparison of Test Accuracy for Different Model Configurations")
save_fig("training_results.png")
