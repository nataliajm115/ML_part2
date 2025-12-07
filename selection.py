import os
import polars as pl
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from os import getenv
from pathlib import Path
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, RidgeCV
from sklearn.metrics import mean_squared_error

#=== Helper to auto-save figures ===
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
    getenv("ISLP_DATADIR")
    or "/home/natal/ML/ALL CSV FILES - 2nd Edition"
)

College_csv = ISLP_DATADIR / "College.csv"

df_pl = pl.read_csv(
    College_csv,
    null_values=["?", "NA", ""],
    infer_schema_length=1000,
)

# Inspect dtypes
print(df_pl.schema)
print(df_pl.null_count())

df_pl = df_pl.drop("")


df_pl = df_pl.with_columns([
    (pl.col("Private") == "Yes").cast(pl.Int64).alias("Private_bin")
]).drop("Private") # 1 if private 0 if public


X = df_pl.drop("Apps").to_numpy()
y = df_pl["Apps"].to_numpy()

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,
    random_state=123
)

# part b linear regression
linreg = LinearRegression()
linreg.fit(X_train, y_train)

y_pred_train = linreg.predict(X_train)
y_pred_test = linreg.predict(X_test)

train_mse = mean_squared_error(y_train, y_pred_train)
test_mse = mean_squared_error(y_test, y_pred_test)

print("Training MSE:", f"{train_mse: .3f}")
print("Test MSE:", f"{test_mse: .3f}")

# standarize dataset
X_mean = X_train.mean(axis=0)
X_stdv = X_train.std(axis=0)

X_train_std = (X_train - X_mean) / X_stdv
X_test_std  = (X_test  - X_mean) / X_stdv

# shrinkage path
lambdas = 10**np.linspace(5, -2, 100)
coefs = []

for lam in lambdas:
    ridge = Ridge(alpha=lam)
    ridge.fit(X_train_std, y_train)
    coefs.append(ridge.coef_)

coefs = np.array(coefs)

plt.figure(figsize=(8,6))
plt.plot(-np.log(lambdas), coefs)
plt.xlabel("-log(lambda)")
plt.ylabel("Coefficients")
plt.title("Ridge Coefficient Shrinkage Path")
plt.grid(True)
save_fig("ridge_shrinkage_path.png", dpi=120)

# cross validation
alphas = 10**np.linspace(-3, 3, 100)

ridgeCV = RidgeCV(alphas=alphas, store_cv_values=False)
ridgeCV.fit(X_train_std, y_train)

print("Best lambda (alpha):", ridgeCV.alpha_)
print("Ridge coefficients:", ridgeCV.coef_)

# mse's
y_pred_train = ridgeCV.predict(X_train_std)
y_pred_test  = ridgeCV.predict(X_test_std)

train_mse = mean_squared_error(y_train, y_pred_train)
test_mse  = mean_squared_error(y_test, y_pred_test)

print("Ridge Train MSE:", train_mse)
print("Ridge Test MSE:", test_mse)

