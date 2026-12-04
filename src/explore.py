"""What drives churn? Run from the repo root:  python src/explore.py"""
from pathlib import Path
import polars as pl
from cleaning import load_raw, clean

pl.Config.set_tbl_cols(-1)
pl.Config.set_tbl_rows(40)
pl.Config.set_tbl_width_chars(200)

df = clean(load_raw())

# Q1: churn rate by contract type
q1 = (df.group_by("contract_type")
        .agg(pl.len().alias("customers"), pl.col("churn").mean().round(3).alias("churn_rate"))
        .sort("churn_rate", descending=True))
print("Q1: Churn rate by contract type")
print(q1)

# Q2 (own question): among customers who left, why did they leave, by contract type?
q2 = (df.filter(pl.col("churn") == 1)
        .group_by("contract_type", "cancellation_reason")
        .agg(pl.len().alias("churners"))
        .with_columns((pl.col("churners") / pl.col("churners").sum().over("contract_type"))
                      .round(3).alias("share_of_contract_churn"))
        .sort(["contract_type", "churners"], descending=[False, True]))
print("\nQ2: Cancellation reasons among churners, by contract type")
print(q2)

# Lazy version of a Q1-style query: first-year churn by contract, scanned from the cleaned file
Path("data/clean").mkdir(parents=True, exist_ok=True)
df.write_csv("data/clean/churn_clean.csv")
q_lazy = (pl.scan_csv("data/clean/churn_clean.csv")
            .filter(pl.col("tenure_months") <= 12)
            .group_by("contract_type")
            .agg(pl.len().alias("customers"),
                 pl.col("churn").mean().round(3).alias("first_year_churn_rate")))
print("\nLazy query plan (.explain()):")
print(q_lazy.explain())
print("\nLazy query result:")
print(q_lazy.collect())
