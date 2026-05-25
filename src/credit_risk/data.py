from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from credit_risk.config import RANDOM_SEED

LOAN_PURPOSES = [
    "debt_consolidation",
    "home_improvement",
    "medical",
    "small_business",
    "major_purchase",
    "education",
]
HOME_OWNERSHIP = ["rent", "mortgage", "own"]
STATES = ["CA", "TX", "NY", "FL", "IL", "GA", "WA", "NC", "AZ", "MA"]


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-values))


def generate_credit_data(rows: int = 12_000, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Generate a realistic synthetic credit risk dataset without private borrower data."""
    rng = np.random.default_rng(seed)

    age = np.clip(rng.normal(39, 11, rows).round(), 21, 72)
    annual_income = np.clip(rng.lognormal(mean=11.05, sigma=0.48, size=rows), 22_000, 260_000)
    employment_length_years = np.clip((age - 20) * rng.beta(2.5, 3.0, rows), 0, 35)
    credit_history_years = np.clip((age - 18) * rng.beta(2.8, 2.4, rows), 0.5, 45)

    debt_to_income = np.clip(rng.beta(2.4, 5.5, rows) + rng.normal(0, 0.03, rows), 0.02, 0.82)
    revolving_utilization = np.clip(rng.beta(2.0, 3.2, rows) + rng.normal(0, 0.05, rows), 0.01, 0.98)
    num_open_credit_lines = np.clip(rng.poisson(7, rows) + 1, 1, 24)
    late_lambda = 0.1 + 1.9 * revolving_utilization + 1.2 * np.maximum(debt_to_income - 0.35, 0)
    num_late_payments_12m = np.clip(rng.poisson(late_lambda), 0, 10)

    loan_amount = np.clip(
        rng.normal(17_500, 7_000, rows)
        + 0.06 * annual_income
        + 6_000 * (debt_to_income > 0.45),
        2_000,
        60_000,
    )
    loan_to_income = loan_amount / annual_income

    loan_purpose = rng.choice(LOAN_PURPOSES, rows, p=[0.42, 0.16, 0.12, 0.10, 0.12, 0.08])
    home_ownership = rng.choice(HOME_OWNERSHIP, rows, p=[0.43, 0.42, 0.15])
    state = rng.choice(STATES, rows)

    purpose_risk = pd.Series(loan_purpose).map(
        {
            "debt_consolidation": 0.20,
            "home_improvement": -0.05,
            "medical": 0.23,
            "small_business": 0.36,
            "major_purchase": -0.10,
            "education": 0.08,
        }
    ).to_numpy()
    housing_risk = pd.Series(home_ownership).map({"rent": 0.20, "mortgage": -0.12, "own": -0.18}).to_numpy()

    log_odds = (
        -3.2
        + 2.7 * debt_to_income
        + 2.1 * revolving_utilization
        + 0.34 * num_late_payments_12m
        + 1.9 * loan_to_income
        - 0.000010 * annual_income
        - 0.035 * employment_length_years
        - 0.025 * credit_history_years
        + purpose_risk
        + housing_risk
        + rng.normal(0, 0.45, rows)
    )
    default_probability = _sigmoid(log_odds)
    defaulted = rng.binomial(1, default_probability)

    frame = pd.DataFrame(
        {
            "age": age.astype(int),
            "annual_income": annual_income.round(2),
            "employment_length_years": employment_length_years.round(1),
            "debt_to_income": debt_to_income.round(3),
            "credit_history_years": credit_history_years.round(1),
            "num_open_credit_lines": num_open_credit_lines.astype(int),
            "num_late_payments_12m": num_late_payments_12m.astype(int),
            "revolving_utilization": revolving_utilization.round(3),
            "loan_amount": loan_amount.round(2),
            "loan_to_income": loan_to_income.round(3),
            "loan_purpose": loan_purpose,
            "home_ownership": home_ownership,
            "state": state,
            "defaulted": defaulted.astype(int),
        }
    )
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic credit risk data.")
    parser.add_argument("--rows", type=int, default=12_000)
    parser.add_argument("--output", type=Path, default=Path("data/raw/loan_applications.csv"))
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    data = generate_credit_data(rows=args.rows)
    data.to_csv(args.output, index=False)
    print(f"Wrote {len(data):,} rows to {args.output}")


if __name__ == "__main__":
    main()

