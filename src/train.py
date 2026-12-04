"""Compare three churn models with 3-fold stratified CV (seed 314) and save the chosen one.
Run from the repo root:  python src/train.py              (CV table + save)
                         python src/train.py --save-only  (skip CV, just refit and save)"""
import sys
import time
from pathlib import Path

import joblib
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from tabicl import TabICLClassifier

from cleaning import load_raw, clean

NUM = ["age", "tenure_months", "monthly_charges", "total_charges"]
CAT = ["gender", "contract_type", "payment_method", "paperless_billing", "internet_service",
       "phone_service", "online_security", "tech_support"]
FEATURES = NUM + CAT   # excludes customer_id (an ID) and cancellation_reason (target leakage, issue #7)
CHOSEN = "Logistic regression"   # set after reading the CV table, then rerun with --save-only


def prep():
    # Preprocessing lives inside each pipeline, so it is refit on every training fold (no leakage)
    return make_column_transformer(
        (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUM),  # median fills age=0 nulls
        (OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT))


def build_models():
    return {
        "Logistic regression": make_pipeline(prep(), LogisticRegression(max_iter=1000)),
        "HistGradientBoosting": make_pipeline(prep(), HistGradientBoostingClassifier(random_state=314)),
        "TabICL": make_pipeline(prep(), TabICLClassifier()),
    }


def main():
    df = clean(load_raw()).to_pandas()
    X, y = df[FEATURES], df["churn"].astype(int)
    models = build_models()

    if "--save-only" not in sys.argv:
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=314)
        print("| Model | Mean AUC ± SD (3 folds) | Time (3 folds) |")
        print("|---|---|---|", flush=True)
        for name, model in models.items():
            t0 = time.perf_counter()
            auc = cross_val_score(model, X, y, cv=cv, scoring="roc_auc")
            secs = time.perf_counter() - t0
            print(f"| {name} | {auc.mean():.3f} ± {auc.std():.3f} | {secs:.1f} s |", flush=True)

    final = models[CHOSEN].fit(X, y)
    Path("models").mkdir(exist_ok=True)
    joblib.dump({"model": final, "features": FEATURES, "name": CHOSEN}, "models/churn_model.joblib")
    print(f"\nSaved {CHOSEN} (trained on all {len(X)} rows) to models/churn_model.joblib")


if __name__ == "__main__":
    main()
