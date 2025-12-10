import torch
import torch.nn as nn
import numpy as np
import pandas as pd

from ISLP import load_data
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import r2_score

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