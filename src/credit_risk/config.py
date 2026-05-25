from __future__ import annotations

from pathlib import Path

RANDOM_SEED = 42
TARGET = "defaulted"

NUMERIC_FEATURES = [
    "age",
    "annual_income",
    "employment_length_years",
    "debt_to_income",
    "credit_history_years",
    "num_open_credit_lines",
    "num_late_payments_12m",
    "revolving_utilization",
    "loan_amount",
    "loan_to_income",
]

CATEGORICAL_FEATURES = ["loan_purpose", "home_ownership", "state"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

MODEL_PATH = Path("models/credit_risk_model.joblib")

