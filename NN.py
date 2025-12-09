import polars as pl

from os import getenv
from pathlib import Path
from dotenv import load_dotenv


load_dotenv(".envrc")

ISLP_DATADIR = Path(
    getenv("ISLP_DATADIR") or ("/home/natal/ML/ALL CSV FILES - 2nd Edition")
)

Default = ISLP_DATADIR / "Default.csv"
default_df = pl.read_csv(Default, infer_schema_length=1000)

