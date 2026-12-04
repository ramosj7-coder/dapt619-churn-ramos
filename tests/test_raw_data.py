"""What should the raw data look like? Run from the repo root:  pytest -v tests/test_raw_data.py"""
import polars as pl
import pytest
from cleaning import load_raw


@pytest.fixture(scope="module")
def raw():
    return load_raw()


# example 1: a test that passes
def test_churn_is_binary(raw):
    assert set(raw["churn"].unique()) <= {0, 1}


# example 2: a test that fails, and says how badly in its message
def test_customer_id_unique(raw):
    n = raw["customer_id"].is_duplicated().sum()
    assert n == 0, f"{n} rows share a customer_id"


# step 1: ages and tenure are plausible
def test_age_plausible(raw):
    bad = raw.filter(~pl.col("age").is_between(18, 100))
    assert bad.height == 0, f"{bad.height} rows have age outside 18-100: {bad['age'].unique().to_list()}"


def test_tenure_in_range(raw):
    bad = raw.filter(~pl.col("tenure_months").is_between(0, 72))
    assert bad.height == 0, f"{bad.height} rows have tenure outside 0-72 months"


# step 2: charges make sense
def test_monthly_charges_positive(raw):
    bad = raw.filter(pl.col("monthly_charges") <= 0)
    assert bad.height == 0, f"{bad.height} rows have monthly_charges <= 0"


def test_total_charges_present(raw):
    n = raw["total_charges"].null_count()
    assert n == 0, f"{n} rows are missing total_charges"


# step 3: category columns only contain the labels you expect
EXPECTED = {
    "contract_type":     {"Month-to-month", "One year", "Two year"},
    "payment_method":    {"Electronic check", "Mailed check", "Credit card", "Bank transfer"},
    "gender":            {"Male", "Female"},
    "internet_service":  {"Fiber optic", "DSL", "No"},
    "paperless_billing": {"Yes", "No"},
    "phone_service":     {"Yes", "No"},
    "online_security":   {"Yes", "No", "No internet service"},
    "tech_support":      {"Yes", "No", "No internet service"},
}

@pytest.mark.parametrize("col, allowed", EXPECTED.items())
def test_category_labels(raw, col, allowed):
    unexpected = set(raw[col].unique().to_list()) - allowed
    assert not unexpected, f"{col} has unexpected labels: {[repr(v) for v in unexpected]}"


# step 4: billing team rule - total_charges should be roughly tenure x monthly_charges
def test_total_charges_match_billing_history(raw):
    billed = raw.filter(pl.col("tenure_months") > 0, pl.col("total_charges").is_not_null())
    ratio = billed["total_charges"] / (billed["tenure_months"] * billed["monthly_charges"])
    n = (~ratio.is_between(0.5, 1.5)).sum()
    assert n == 0, f"{n} rows have total_charges inconsistent with tenure x monthly_charges"
