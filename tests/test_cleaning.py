"""clean() must fix each documented issue. Every test here must pass."""
import polars as pl
import pytest
from cleaning import clean


@pytest.fixture
def messy():
    return pl.DataFrame({
        "customer_id":     ["A1", "A1", "B2", "C3"],
        "age":             [34, 34, 0, 61],
        "tenure_months":   [12, 12, 24, 0],
        "contract_type":   ["Month-to-month", "Month-to-month", "month-to-month", "Two year"],
        "payment_method":  ["Credit card", "Credit card", "Electronic check ", "Mailed check"],
        "monthly_charges": [50.0, 50.0, -80.0, 20.0],
        "total_charges":   [600.0, 600.0, 1920.0, None],
        "churn":           [0, 0, 1, 0],
    })


def test_exact_duplicates_removed(messy):
    out = clean(messy)
    assert out.height == 3 and out["customer_id"].is_unique().all()


def test_labels_normalized(messy):
    out = clean(messy)
    assert set(out["contract_type"].to_list()) == {"Month-to-month", "Two year"}
    assert "Electronic check" in out["payment_method"].to_list()


def test_negative_charge_made_positive(messy):
    out = clean(messy)
    assert out.filter(pl.col("customer_id") == "B2")["monthly_charges"][0] == 80.0


def test_age_zero_becomes_null(messy):
    out = clean(messy)
    assert out.filter(pl.col("customer_id") == "B2")["age"][0] is None


def test_new_customer_total_filled_with_zero(messy):
    out = clean(messy)
    assert out.filter(pl.col("customer_id") == "C3")["total_charges"][0] == 0.0
