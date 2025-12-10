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
