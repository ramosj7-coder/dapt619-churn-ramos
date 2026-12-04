import polars as pl
pl.Config.set_tbl_cols(-1)
pl.Config.set_tbl_width_chars(250)
pl.Config.set_fmt_str_lengths(60)
raw = pl.read_csv("data/raw/churn_raw.csv", infer_schema=False)
print(raw.shape)
print(raw.head())
for c in raw.columns:
    s = raw[c]
    print(f"\n== {c}: nulls={s.null_count()}, unique={s.n_unique()}")
    print(s.value_counts(sort=True).head(10))
