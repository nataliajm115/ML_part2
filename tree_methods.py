import polars as pl
import numpy as np

from os import getenv
from pathlib import Path
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split

load_dotenv(".envrc")

ISLP_DATADIR = Path(
    getenv("ISLP_DATADIR")
    or "/home/natal/ML/ALL CSV FILES - 2nd Edition"
)

OJ_csv = ISLP_DATADIR / "OJ.csv"

df_pl = pl.read_csv(
    OJ_csv,
    null_values=["?", "NA", ""],
    infer_schema_length=1000,
)

# Inspect dtypes
print(df_pl.schema)
print(df_pl.null_count())

df = df_pl.to_pandas()

X = df.drop(columns=["Purchase"])
y = df["Purchase"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    train_size=800,
    random_state=123,
    stratify=y    # This keeps the CH/MM proportions similar
)
