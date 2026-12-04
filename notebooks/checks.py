import polars as pl
pl.Config.set_tbl_cols(-1); pl.Config.set_tbl_width_chars(250)
pl.Config.set_fmt_str_lengths(60); pl.Config.set_tbl_rows(30)

raw = pl.read_csv("data/raw/churn_raw.csv", infer_schema=False)
NUM = ["age", "tenure_months", "monthly_charges", "total_charges"]
df = raw.with_columns([pl.col(c).cast(pl.Float64, strict=False).alias(c + "_num") for c in NUM])

print("\n## 1. Numeric ranges")
print(df.select([c + "_num" for c in NUM]).describe())

print("\n## 2. Values that won't convert to numbers")
for c in NUM:
    bad = df.filter(pl.col(c).is_not_null() & pl.col(c + "_num").is_null())
    print(c, bad.height, bad[c].unique().to_list()[:10])

print("\n## 3. Duplicate IDs: exact copies or conflicting?")
dups = raw.filter(pl.col("customer_id").is_duplicated()).sort("customer_id")
print("rows sharing an id:", dups.height, "| exact duplicate rows:", raw.is_duplicated().sum())
print(dups.head(8))

print("\n## 4. Ages outside 18-100")
print(df.filter(~pl.col("age_num").is_between(18, 100)).select("customer_id", "age"))

print("\n## 5. Monthly charges <= 0")
print(df.filter(pl.col("monthly_charges_num") <= 0).select("customer_id", "monthly_charges", "tenure_months"))

print("\n## 6. Exact label spellings (repr shows hidden spaces)")
for c in ["contract_type", "payment_method"]:
    print(c, [repr(v) for v in raw[c].unique().to_list()])

print("\n## 7. Missing total_charges: what tenure?")
print(df.filter(pl.col("total_charges").is_null()).group_by("tenure_months").len().sort("tenure_months"))
print("rows with tenure 0:", df.filter(pl.col("tenure_months_num") == 0).height)

print("\n## 8. The 18.5 spike: who has it?")
spike = df.filter(pl.col("monthly_charges_num") == 18.5)
print(spike.group_by("internet_service", "phone_service").len())
print(spike.select("customer_id", "tenure_months", "internet_service", "total_charges", "churn").head(10))

print("\n## 9. total_charges vs tenure x monthly")
chk = (df.filter(pl.col("tenure_months_num") > 0, pl.col("total_charges_num").is_not_null())
         .with_columns((pl.col("total_charges_num") /
                        (pl.col("tenure_months_num") * pl.col("monthly_charges_num"))).alias("ratio")))
print(chk["ratio"].describe())
print("ratio outside 0.5-1.5:", chk.filter(~pl.col("ratio").is_between(0.5, 1.5)).height)

print("\n## 10. cancellation_reason vs churn")
print(raw.group_by("churn", pl.col("cancellation_reason").is_null().alias("reason_missing")).len())
