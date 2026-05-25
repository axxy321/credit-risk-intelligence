from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from churn_command.config import RANDOM_SEED

SEGMENTS = ["startup", "mid_market", "enterprise"]
PLAN_TIERS = ["starter", "growth", "scale", "enterprise"]
REGIONS = ["North America", "Europe", "APAC", "LATAM"]
CHANNELS = ["product_led", "sales_led", "partner", "marketplace"]
CONTRACTS = ["monthly", "annual"]
TRENDS = ["improving", "flat", "declining"]


def sigmoid(value: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-value))


def generate_saas_churn_data(rows: int = 15_000, seed: int = RANDOM_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    segment = rng.choice(SEGMENTS, rows, p=[0.48, 0.36, 0.16])
    plan_tier = rng.choice(PLAN_TIERS, rows, p=[0.34, 0.31, 0.23, 0.12])
    region = rng.choice(REGIONS, rows, p=[0.48, 0.27, 0.18, 0.07])
    acquisition_channel = rng.choice(CHANNELS, rows, p=[0.44, 0.34, 0.14, 0.08])
    contract_type = rng.choice(CONTRACTS, rows, p=[0.46, 0.54])
    health_trend = rng.choice(TRENDS, rows, p=[0.24, 0.48, 0.28])

    segment_multiplier = pd.Series(segment).map(
        {"startup": 1.0, "mid_market": 2.4, "enterprise": 7.0}
    ).to_numpy()
    tier_multiplier = pd.Series(plan_tier).map(
        {"starter": 1.0, "growth": 1.8, "scale": 3.4, "enterprise": 7.5}
    ).to_numpy()

    monthly_recurring_revenue = np.clip(
        rng.lognormal(6.1, 0.65, rows) * segment_multiplier * tier_multiplier,
        120,
        95_000,
    )
    account_age_months = np.clip(rng.gamma(3.2, 7.5, rows), 1, 96)
    licensed_seats = np.clip(
        rng.poisson(8 * segment_multiplier * tier_multiplier) + 3,
        2,
        900,
    )
    seat_utilization = np.clip(
        rng.beta(4.2, 2.6, rows)
        - 0.16 * (health_trend == "declining")
        + 0.08 * (health_trend == "improving"),
        0.04,
        1.0,
    )
    active_users = np.maximum(1, np.floor(licensed_seats * seat_utilization)).astype(int)
    weekly_logins_per_user = np.clip(
        rng.gamma(3.0, 1.2, rows)
        + 1.1 * (health_trend == "improving")
        - 1.5 * (health_trend == "declining"),
        0,
        18,
    )
    days_since_last_login = np.clip(
        rng.gamma(2.0, 4.5, rows)
        + 8 * (health_trend == "declining")
        - 3 * (health_trend == "improving"),
        0,
        90,
    )
    feature_adoption_score = np.clip(
        rng.beta(3.4, 2.6, rows)
        + 0.12 * (plan_tier == "enterprise")
        - 0.15 * (health_trend == "declining"),
        0,
        1,
    )
    support_tickets_30d = np.clip(
        rng.poisson(0.8 + 2.6 * (1 - feature_adoption_score) + 1.8 * (health_trend == "declining")),
        0,
        25,
    )
    critical_tickets_30d = np.clip(rng.poisson(0.08 + 0.18 * support_tickets_30d), 0, 8)
    nps_score = np.clip(
        rng.normal(38, 24, rows)
        + 22 * feature_adoption_score
        - 6 * support_tickets_30d
        - 12 * (health_trend == "declining"),
        -100,
        100,
    )
    payment_failures_90d = np.clip(
        rng.poisson(0.08 + 0.55 * (contract_type == "monthly") + 0.25 * (segment == "startup")),
        0,
        8,
    )
    discount_percent = np.clip(
        rng.beta(1.8, 8.0, rows) * 55 + 8 * (acquisition_channel == "partner"),
        0,
        70,
    )
    contract_months_remaining = np.where(
        contract_type == "annual",
        rng.integers(1, 13, rows),
        rng.integers(0, 2, rows),
    )
    admin_engagement_score = np.clip(
        rng.beta(3.0, 2.8, rows)
        + 0.12 * (health_trend == "improving")
        - 0.18 * (health_trend == "declining"),
        0,
        1,
    )
    integrations_connected = np.clip(
        rng.poisson(1.2 + 4.0 * feature_adoption_score + 1.3 * (plan_tier == "enterprise")),
        0,
        15,
    )

    churn_log_odds = (
        -3.1
        + 2.4 * (1 - seat_utilization)
        + 2.1 * (1 - feature_adoption_score)
        + 0.075 * days_since_last_login
        + 0.18 * support_tickets_30d
        + 0.34 * critical_tickets_30d
        - 0.018 * nps_score
        + 0.42 * payment_failures_90d
        + 0.018 * discount_percent
        - 0.08 * contract_months_remaining
        - 1.2 * admin_engagement_score
        - 0.09 * integrations_connected
        + 0.52 * (contract_type == "monthly")
        + 0.42 * (segment == "startup")
        + 0.35 * (health_trend == "declining")
        - 0.28 * (health_trend == "improving")
        + rng.normal(0, 0.55, rows)
    )
    churn_probability = sigmoid(churn_log_odds)
    churned_next_30d = rng.binomial(1, churn_probability)

    return pd.DataFrame(
        {
            "customer_id": [f"CUST-{index:06d}" for index in range(1, rows + 1)],
            "monthly_recurring_revenue": monthly_recurring_revenue.round(2),
            "account_age_months": account_age_months.round(1),
            "active_users": active_users,
            "licensed_seats": licensed_seats.astype(int),
            "seat_utilization": seat_utilization.round(3),
            "weekly_logins_per_user": weekly_logins_per_user.round(2),
            "days_since_last_login": days_since_last_login.round(1),
            "feature_adoption_score": feature_adoption_score.round(3),
            "support_tickets_30d": support_tickets_30d.astype(int),
            "critical_tickets_30d": critical_tickets_30d.astype(int),
            "nps_score": nps_score.round(1),
            "payment_failures_90d": payment_failures_90d.astype(int),
            "discount_percent": discount_percent.round(1),
            "contract_months_remaining": contract_months_remaining.astype(int),
            "admin_engagement_score": admin_engagement_score.round(3),
            "integrations_connected": integrations_connected.astype(int),
            "segment": segment,
            "plan_tier": plan_tier,
            "region": region,
            "acquisition_channel": acquisition_channel,
            "contract_type": contract_type,
            "health_trend": health_trend,
            "churned_next_30d": churned_next_30d.astype(int),
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate SaaS churn data.")
    parser.add_argument("--rows", type=int, default=15_000)
    parser.add_argument("--output", type=Path, default=Path("data/churn/saas_customers.csv"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data = generate_saas_churn_data(args.rows)
    data.to_csv(args.output, index=False)
    print(f"Wrote {len(data):,} customers to {args.output}")


if __name__ == "__main__":
    main()

