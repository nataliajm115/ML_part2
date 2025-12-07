import os
import polars as pl
import pandas as pd
import matplotlib.pyplot as plt

from os import getenv
from pathlib import Path
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split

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

df = df_pl.drop("")

X = df_pl.drop("Apps").to_numpy()
y = df_pl["Apps"].to_numpy()

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,
    random_state=123
)