import polars as pl

from os import getenv
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(".envrc")

ISLP_DATADIR = Path(
    getenv("ISLP_DATADIR")
    or "/home/natal/ML/ALL CSV FILES - 2nd Edition"
)

OJ_csv = ISLP_DATADIR / "OJ.csv"

df = pl.read_csv(
    OJ_csv,
    null_values=["?", "NA", ""],
    infer_schema_length=1000,
)

# 1a) Inspect dtypes
print(df.schema)
print(df.null_count())