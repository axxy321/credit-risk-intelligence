from __future__ import annotations

import numpy as np
import pandas as pd


def feature_importance(model) -> pd.DataFrame:
    names = model.named_steps["preprocessor"].get_feature_names_out()
    values = model.named_steps["model"].feature_importances_
    frame = pd.DataFrame({"feature": names, "importance": values})
    return frame.sort_values("importance", ascending=False).reset_index(drop=True)


def assign_retention_play(row: pd.Series) -> str:
    if row["payment_failures_90d"] >= 2:
        return "Finance rescue: fix billing friction and recover payment"
    if row["critical_tickets_30d"] >= 2 or row["support_tickets_30d"] >= 7:
        return "Executive support sprint: close severe product blockers"
    if row["feature_adoption_score"] < 0.35 or row["integrations_connected"] <= 1:
        return "Adoption acceleration: workflow training plus integration setup"
    if row["seat_utilization"] < 0.45 or row["weekly_logins_per_user"] < 1.5:
        return "Usage revival: admin enablement and team activation"
    if row["contract_months_remaining"] <= 1:
        return "Renewal save: commercial offer and success plan"
    return "Standard success check-in"


def build_retention_queue(scored: pd.DataFrame, top_share: float = 0.12) -> pd.DataFrame:
    queue_size = max(25, int(len(scored) * top_share))
    queue = scored.sort_values("churn_probability", ascending=False).head(queue_size).copy()
    queue["retention_play"] = queue.apply(assign_retention_play, axis=1)
    queue["expected_revenue_at_risk"] = (
        queue["monthly_recurring_revenue"] * queue["churn_probability"] * 12
    ).round(2)
    queue["save_probability_after_play"] = np.select(
        [
            queue["retention_play"].str.startswith("Executive"),
            queue["retention_play"].str.startswith("Adoption"),
            queue["retention_play"].str.startswith("Usage"),
            queue["retention_play"].str.startswith("Finance"),
            queue["retention_play"].str.startswith("Renewal"),
        ],
        [0.34, 0.29, 0.24, 0.21, 0.26],
        default=0.12,
    )
    queue["expected_saved_arr"] = (
        queue["monthly_recurring_revenue"]
        * 12
        * queue["churn_probability"]
        * queue["save_probability_after_play"]
    ).round(2)
    return queue


def portfolio_summary(scored: pd.DataFrame, retention_queue: pd.DataFrame) -> dict[str, float | int]:
    revenue_at_risk = float((scored["monthly_recurring_revenue"] * scored["churn_probability"] * 12).sum())
    expected_saved = float(retention_queue["expected_saved_arr"].sum())
    return {
        "customers_scored": int(len(scored)),
        "predicted_churn_rate": round(float(scored["churn_probability"].mean()), 4),
        "annual_revenue_at_risk": round(revenue_at_risk, 2),
        "retention_queue_size": int(len(retention_queue)),
        "expected_saved_arr": round(expected_saved, 2),
        "top_decile_avg_risk": round(
            float(scored.sort_values("churn_probability", ascending=False).head(max(1, len(scored) // 10))["churn_probability"].mean()),
            4,
        ),
    }

