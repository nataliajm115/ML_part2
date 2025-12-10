import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import random

from ISLP import load_data
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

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
y_tensor = torch.tensor(y.values, dtype=torch.float32).view(-1, 1)  # Make y 2D (for RNN)

class RNNModel(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(RNNModel, self).__init__()
        self.rnn = nn.RNN(input_size=input_size, hidden_size=hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)  # Output layer

    def forward(self, x):
        rnn_out, _ = self.rnn(x)  # Forward pass through the RNN layer
        out = self.fc(rnn_out[:, -1, :])  # Take the last output (for time series)
        return out

# Reshape data for RNN (add sequence dimension)
X_tensor = X_tensor.unsqueeze(1)  # Add an extra dimension for time step (sequence length = 1)

X_train, X_val, y_train, y_val = train_test_split(X_tensor, y_tensor, test_size=0.2, random_state=42)

input_size = X_train.shape[2]  # Number of features (input size)
hidden_size = 64  # Number of hidden units
output_size = 1

model = RNNModel(input_size, hidden_size, output_size)
criterion = nn.MSELoss()  # Mean Squared Error for regression
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# training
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

    # Print the loss every 10 epochs
    if (epoch + 1) % 10 == 0:
        print(f'Epoch [{epoch + 1}/{num_epochs}], '
              f'Training Loss: {train_loss.item():.4f}, '
              f'Validation Loss: {val_loss.item():.4f}')