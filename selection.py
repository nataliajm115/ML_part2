import os
import polars as pl
import matplotlib.pyplot as plt
import numpy as np

from os import getenv
from pathlib import Path
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LinearRegression, Ridge, RidgeCV, Lasso, LassoCV
from sklearn.metrics import mean_squared_error
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline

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

ols_test_mse = test_mse

# standarize dataset
X_mean = X_train.mean(axis=0)
X_stdv = X_train.std(axis=0)

X_train_std = (X_train - X_mean) / X_stdv
X_test_std  = (X_test  - X_mean) / X_stdv

# shrinkage path
predictor_names = df_pl.drop("Apps").columns
# lambdas for shrinkage path
lambdas = 10**np.linspace(5, -2, 100)

coefs = []

for lam in lambdas:
    ridge = Ridge(alpha=lam)
    ridge.fit(X_train_std, y_train)
    coefs.append(ridge.coef_)

coefs = np.array(coefs)

# --- Plot ---
plt.figure(figsize=(12, 8))

for i in range(coefs.shape[1]):
    plt.plot(
        np.log10(lambdas),       # nicer scale
        coefs[:, i],
        label=predictor_names[i]
    )

plt.xlabel("log10(lambda)", fontsize=14)
plt.ylabel("Coefficient value", fontsize=14)
plt.title("Ridge Coefficient Shrinkage Path", fontsize=16)
plt.grid(True)

# put legend outside the plot so lines remain visible
plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
plt.tight_layout()
save_fig("ridge_shrinkage_path.png", dpi=120)

# cross validation
alphas = 10**np.linspace(-3, 3, 100)

ridgeCV = RidgeCV(alphas=alphas)
ridgeCV.fit(X_train_std, y_train)

# predictor names in correct order
predictor_names = df_pl.drop("Apps").columns

print("\n=== Ridge Regression Results ===")
print(f"Best lambda (alpha): {ridgeCV.alpha_}\n")

print("Coefficients:")
for name, coef in zip(predictor_names, ridgeCV.coef_):
    print(f"  {name:15s} : {coef:10.4f}")

print("\nTrain MSE:", train_mse)
print("Test MSE :", test_mse)

ridge_test_mse = test_mse

# lasso

# shrinkage path
lambdas = 10**np.linspace(2, -3, 100)   # Lasso prefers smaller λ ranges
coefs_lasso = []

for lam in lambdas:
    lasso = Lasso(alpha=lam, max_iter=10000)
    lasso.fit(X_train_std, y_train)
    coefs_lasso.append(lasso.coef_)

coefs_lasso = np.array(coefs_lasso)

plt.figure(figsize=(12, 8))

for i in range(coefs.shape[1]):
    plt.plot(np.log10(lambdas), coefs[:, i], label=predictor_names[i])

plt.xlabel("log10(lambda)", fontsize=14)
plt.ylabel("Coefficient value", fontsize=14)
plt.title("Lasso Coefficient Shrinkage Path", fontsize=16)
plt.grid(True)

plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
plt.tight_layout()
save_fig("lasso_shrinkage.png")

# cross-validation
alphas = 10**np.linspace(-3, 1, 100)

lassoCV = LassoCV(alphas=alphas, cv=10, max_iter=20000)
lassoCV.fit(X_train_std, y_train)

print("\n=== Lasso Regression Results ===")
print(f"Best lambda (alpha): {lassoCV.alpha_}\n")

# coefficients
print("Coefficients:")
for name, coef in zip(predictor_names, lassoCV.coef_):
    print(f"  {name:15s} : {coef:10.4f}")

# mse
y_pred_train = lassoCV.predict(X_train_std)
y_pred_test  = lassoCV.predict(X_test_std)

train_mse = mean_squared_error(y_train, y_pred_train)
test_mse  = mean_squared_error(y_test, y_pred_test)

print("\nLasso Train MSE:", train_mse)
print("Lasso Test MSE :", test_mse)
lasso_test_mse = test_mse


# PCR with cross validation
pcr = Pipeline([
    ("pca", PCA()),
    ("linreg", LinearRegression())
])

n_components = list(range(1, X_train_std.shape[1] + 1))

param_grid = {"pca__n_components": n_components}

grid = GridSearchCV(
    pcr,
    param_grid,
    cv=10,
    scoring="neg_mean_squared_error"
)

grid.fit(X_train_std, y_train)

best_k = grid.best_params_["pca__n_components"]
print("Best number of components:", best_k)

# fit model
pca_final = PCA(n_components=best_k)
X_train_pca = pca_final.fit_transform(X_train_std)
X_test_pca  = pca_final.transform(X_test_std)

linreg_final = LinearRegression()
linreg_final.fit(X_train_pca, y_train)

# mse's
y_pred_train = linreg_final.predict(X_train_pca)
y_pred_test  = linreg_final.predict(X_test_pca)

print("PCR Train MSE:", mean_squared_error(y_train, y_pred_train))
print("PCR Test MSE :", mean_squared_error(y_test, y_pred_test))
pcr_test_mse = mean_squared_error(y_test, y_pred_test)

# scree plot
pca_full = PCA().fit(X_train_std)
explained_var = np.cumsum(pca_full.explained_variance_ratio_)

plt.plot(range(1, len(explained_var)+1), explained_var, marker='o')
plt.xlabel("Number of Components")
plt.ylabel("Cumulative Variance Explained")
plt.title("PCR Scree Plot")
plt.grid(True)
save_fig("scree.png")

# comparison of four models
methods = ["OLS", "Ridge", "Lasso", "PCR"]
mse_vals = [ols_test_mse, ridge_test_mse, lasso_test_mse, pcr_test_mse]

plt.figure(figsize=(8,6))
plt.bar(methods, mse_vals)
plt.ylabel("Test MSE")
plt.title("Comparison of Test MSE Across Models")
plt.grid(axis="y")

save_fig("model_comparison_mse.png")