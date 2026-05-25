from __future__ import annotations

RANDOM_SEED = 88
TARGET = "churned_next_30d"

NUMERIC_FEATURES = [
    "monthly_recurring_revenue",
    "account_age_months",
    "active_users",
    "licensed_seats",
    "seat_utilization",
    "weekly_logins_per_user",
    "days_since_last_login",
    "feature_adoption_score",
    "support_tickets_30d",
    "critical_tickets_30d",
    "nps_score",
    "payment_failures_90d",
    "discount_percent",
    "contract_months_remaining",
    "admin_engagement_score",
    "integrations_connected",
]

CATEGORICAL_FEATURES = [
    "segment",
    "plan_tier",
    "region",
    "acquisition_channel",
    "contract_type",
    "health_trend",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

