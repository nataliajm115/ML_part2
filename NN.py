import os
import polars as pl
import matplotlib.pyplot as plt

from os import getenv
from pathlib import Path
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.linear_model import LogisticRegression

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

default = default.with_columns([
    (pl.col("default") == "Yes").cast(pl.Int8).alias("default"),
    (pl.col("student") == "Yes").cast(pl.Int8).alias("student"),
])
print (default.dtypes)

X = default[["balance", "income", "student"]].to_numpy()
y = default["default"].to_numpy()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=1
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
