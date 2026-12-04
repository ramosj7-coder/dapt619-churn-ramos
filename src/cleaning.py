import polars as pl

NUMERIC = ["age", "tenure_months", "monthly_charges", "total_charges"]
CONTRACTS = {"month-to-month": "Month-to-month", "one year": "One year", "two year": "Two year"}


def load_raw(path="data/raw/churn_raw.csv"):
    return pl.read_csv(path)


def clean(df: pl.DataFrame) -> pl.DataFrame:
    """Return a cleaned copy of the raw data. Never modify the raw file.

    One transformation per row of the README issues table. cancellation_reason is kept
    for analysis but must never be a model feature (target leakage, issue #7).
    """
    return (
        df
        # issue 5: stray whitespace in text labels ('Electronic check ')
        .with_columns(pl.col(pl.String).str.strip_chars())
        .with_columns(pl.col(NUMERIC).cast(pl.Float64, strict=False))
        .with_columns(
            # issue 4: one spelling per contract type ('month-to-month' -> 'Month-to-month')
            pl.col("contract_type").str.to_lowercase().replace(CONTRACTS),
            # issue 2: age 0 is a missing-value code, not an age -> null (imputed in the model pipeline)
            pl.when(pl.col("age").is_between(18, 100)).then(pl.col("age")).otherwise(None).alias("age"),
            # issue 3: sign error; total_charges / tenure confirms the magnitude
            pl.col("monthly_charges").abs(),
            # issue 6: tenure-0 customers have not been billed yet -> total_charges = 0
            pl.when(pl.col("total_charges").is_null() & (pl.col("tenure_months") == 0))
              .then(0.0).otherwise(pl.col("total_charges")).alias("total_charges"),
            pl.col("churn").cast(pl.Int8),
        )
        # issue 1: exact duplicate rows (done after normalizing so spelling variants can't hide a copy)
        .unique(maintain_order=True)
    )
