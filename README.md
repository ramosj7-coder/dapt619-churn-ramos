# Customer churn: Jorge Ramos

DAPT 619 · Fall 2026 homework. Instructions: `class-material/HW_instructions.md` in the course repo.

## How to run

```bash
git clone <http://github.com/ramosj7-coder/dapt619-churn-ramos.git>
cd <dapt619-churn-ramos>
conda create -n churn python=3.12 -y
conda activate churn
pip install -r requirements.txt
pytest -v
python src/app.py
```

Expected: the tests show **7 expected failures** in `tests/test_raw_data.py`, each one is a data problem in the raw file, seen in the table below; every test in `tests/test_cleaning.py` passes. Trained model committed in `models\` so it can run without re-training.

## 1. Data issues

| # | Problem | Rows affected | How you found it | What did you do about it, and why |
|---|---|---|---|---|
| 1 | Exact duplicate rows | 20 (20 IDs appear twice; every pair is identical) | `test_customer_id_unique` | Dropped the second copy. The pairs are identical, so nothing is lost, and keeping them would place the same customer in both training and test folds. |
| 2 | `age` = 0 | 35 | `test_age_plausible` (all other ages fall between 18 and 80) | Set to null and imputed the median inside the model pipeline. Zero is a missing-value code, not an age. Imputing inside the pipeline keeps the median from leaking across CV folds. |
| 3 | Negative `monthly_charges` | 4 | `test_monthly_charges_positive`; also `test_total_charges_match_billing_history` | Took the absolute value. For these rows, total ÷ (tenure × monthly) is about −1.0, so the positive `total_charges` confirms the amount and only the sign was entered wrong. |
| 4 | `contract_type` spelled `month-to-month` | 40 | `test_category_labels[contract_type]` | Normalized to `Month-to-month`. Same contract, different capitalization. |
| 5 | `payment_method` with a trailing space (`'Electronic check '`) | 31 | `test_category_labels[payment_method]` (repr exposed the space) | Stripped whitespace from all text columns. Without this, the model sees two payment methods where there is one. |
| 6 | Missing `total_charges` | 42 | `test_total_charges_present` | Filled with 0. All 42 have tenure 0, and every tenure-0 customer is in this group. These are new customers who haven't been billed yet, so 0 is the true value. |
| 7 | `cancellation_reason` leaks the target | All 3,020 | Profiling: filled for all 877 churners, empty for all 2,143 non-churners | Kept in the cleaned data for analysis (Part 2) but excluded from model features. It's recorded only after a customer leaves, so it can't exist at prediction time. |
| 8 | *Investigated, no change:* `monthly_charges` = 18.50 appears 63 times | 63 | Value counts during profiling | All 63 have no internet service, which fits a flat base-plan price rather than a placeholder. Kept as-is. |

`customer_id` is also excluded from model features.

Final `pytest -v` output:

```
=========================== short test summary info ===========================
FAILED tests/test_raw_data.py::test_customer_id_unique - AssertionError: 40 r...
FAILED tests/test_raw_data.py::test_age_plausible - AssertionError: 35 rows h...
FAILED tests/test_raw_data.py::test_monthly_charges_positive - AssertionError...
FAILED tests/test_raw_data.py::test_total_charges_present - AssertionError: 4...
FAILED tests/test_raw_data.py::test_category_labels[contract_type-allowed0]
FAILED tests/test_raw_data.py::test_category_labels[payment_method-allowed1]
FAILED tests/test_raw_data.py::test_total_charges_match_billing_history - Ass...
======================== 7 failed, 13 passed in 0.94s =========================
```

Saved Logistic regression (trained on all 3000 rows) to models/churn_model.joblib


## 2. What drives churn?

### Churn rate by contract type
```
shape: (3, 3)
┌────────────────┬───────────┬────────────┐
│ contract_type  ┆ customers ┆ churn_rate │
│ ---            ┆ ---       ┆ ---        │
│ str            ┆ u32       ┆ f64        │
╞════════════════╪═══════════╪════════════╡
│ Month-to-month ┆ 1638      ┆ 0.439      │
│ One year       ┆ 742       ┆ 0.148      │
│ Two year       ┆ 620       ┆ 0.069      │
└────────────────┴───────────┴────────────┘
```
Month-to-month customers churn at 43.9%, roughly six times the two-year rate (6.9%).

### My question: Based on customers who left; why did they leave (by contract type)?
```
Cancellation reasons among churners, by contract type
shape: (15, 4)
┌────────────────┬─────────────────────┬──────────┬─────────────────────────┐
│ contract_type  ┆ cancellation_reason ┆ churners ┆ share_of_contract_churn │
│ ---            ┆ ---                 ┆ ---      ┆ ---                     │
│ str            ┆ str                 ┆ u32      ┆ f64                     │
╞════════════════╪═════════════════════╪══════════╪═════════════════════════╡
│ Month-to-month ┆ Moved               ┆ 161      ┆ 0.224                   │
│ Month-to-month ┆ Other               ┆ 153      ┆ 0.213                   │
│ Month-to-month ┆ Poor service        ┆ 142      ┆ 0.197                   │
│ Month-to-month ┆ Price               ┆ 134      ┆ 0.186                   │
│ Month-to-month ┆ Competitor offer    ┆ 129      ┆ 0.179                   │
│ One year       ┆ Price               ┆ 27       ┆ 0.245                   │
│ One year       ┆ Poor service        ┆ 24       ┆ 0.218                   │
│ One year       ┆ Other               ┆ 21       ┆ 0.191                   │
│ One year       ┆ Competitor offer    ┆ 20       ┆ 0.182                   │
│ One year       ┆ Moved               ┆ 18       ┆ 0.164                   │
│ Two year       ┆ Other               ┆ 12       ┆ 0.279                   │
│ Two year       ┆ Poor service        ┆ 10       ┆ 0.233                   │
│ Two year       ┆ Competitor offer    ┆ 9        ┆ 0.209                   │
│ Two year       ┆ Price               ┆ 7        ┆ 0.163                   │
│ Two year       ┆ Moved               ┆ 5        ┆ 0.116                   │
└────────────────┴─────────────────────┴──────────┴─────────────────────────┘
```
"Moved" is the top reason among month-to-month churners (22%), and retention can't fix that. Price, poor service, and competitor offers together account for about 56% of month-to-month churn, and those are reasons a retention offer can address. For one-year customers, price leads (24.5%).

### Lazy query plan

```
AGGREGATE[maintain_order: false]
  [len().alias("customers"), col("churn").mean().round().alias("first_year_churn_rate")] BY [col("contract_type")]
  FROM
  simple π 2/2 ["contract_type", "churn"]
    Csv SCAN [data/clean/churn_clean.csv]
    PROJECT 3/15 COLUMNS
    SELECTION: col("tenure_months") <= 12.0
    ESTIMATED ROWS: 2479

Lazy query result:
shape: (3, 3)
┌────────────────┬───────────┬───────────────────────┐
│ contract_type  ┆ customers ┆ first_year_churn_rate │
│ ---            ┆ ---       ┆ ---                   │
│ str            ┆ u32       ┆ f64                   │
╞════════════════╪═══════════╪═══════════════════════╡
│ Month-to-month ┆ 308       ┆ 0.688                 │
│ One year       ┆ 136       ┆ 0.368                 │
│ Two year       ┆ 103       ┆ 0.165                 │
└────────────────┴───────────┴───────────────────────┘
```

What Polars optimized: Polars pushed the `tenure_months <= 12` filter down into the CSV scan (`SELECTION`) and read only the 3 of 15 columns the query needs (`PROJECT 3/15 COLUMNS`), so rows are filtered and unused columns skipped during the read instead of after loading the whole file.

## 3. Model comparison

| Model | Mean AUC ± SD (3 folds) | Time (3 folds) |
|---|---|---|
| Logistic regression | 0.832 ± 0.002 | 0.3 s |
| HistGradientBoosting | 0.809 ± 0.004 | 1.2 s |
| TabICL | 0.839 ± 0.006 | 95.5 s |

Which model I would deploy, and why: I'd put logistic regression in front of the retention team. TabICL scored highest (0.839 vs 0.832), but the 0.007 gap is about one standard deviation of TabICL's own variation, to me that is close to noise. It also took 95.5 seconds compared to 0.3 seconds, very much slower, and needs PyTorch and a downloaded foundation model to run. Logistic regression's coefficients show them why a customer is flagged (month-to-month contract, short tenure, high monthly charges), which matters when someone has to decide what offer to make on the call. It retrains in under a second also, so a monthly refresh as customer behavior shifts isn't a big cost, and it runs on any laptop with no GPU. Gradient boosting finished last (0.809), which could be that churn is driven by additive effects that a linear model can capture already. If the team later needs every bit of accuracy, TabICL could be revisited, but not at the cost of explainability.

## 4. App

![A prediction](screenshots/prediction.png)
![The error message for bad input](screenshots/error.png)
