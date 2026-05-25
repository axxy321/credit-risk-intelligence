from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports" / "churn_command_center"


def clean_feature_name(value: str) -> str:
    return (
        value.replace("numeric__", "")
        .replace("categorical__", "")
        .replace("_", " ")
        .title()
    )


st.set_page_config(page_title="SaaS Churn Command Center", layout="wide")
st.markdown(
    """
    <style>
    .stApp { background: #0f172a; }
    div[data-testid="stMetric"] {
      background: #111827;
      border: 1px solid #334155;
      border-radius: 8px;
      padding: 14px 16px;
      box-shadow: 0 12px 30px rgba(2, 6, 23, 0.24);
    }
    div[data-testid="stMetricLabel"] p { color: #94a3b8 !important; }
    div[data-testid="stMetricValue"] { color: #f8fafc !important; }
    h1, h2, h3 { color: #f8fafc; }
    p, span, label { color: #e5e7eb; }
    </style>
    """,
    unsafe_allow_html=True,
)
st.title("SaaS Churn Command Center")

metrics_path = REPORTS / "metrics.json"
if not metrics_path.exists():
    st.warning("Run the churn project pipeline first: `make churn`.")
    st.stop()

metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
scored = pd.read_csv(REPORTS / "scored_customers.csv")
queue = pd.read_csv(REPORTS / "retention_queue.csv")
importance = pd.read_csv(REPORTS / "feature_importance.csv").head(12)
importance["driver"] = importance["feature"].map(clean_feature_name)

col1, col2, col3, col4 = st.columns(4)
col1.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")
col2.metric("Revenue At Risk", f"${metrics['annual_revenue_at_risk'] / 1_000_000:.1f}M")
col3.metric("Expected Saved ARR", f"${metrics['expected_saved_arr'] / 1_000_000:.1f}M")
col4.metric("Save Queue", f"{metrics['retention_queue_size']:,} accounts")

left, right = st.columns([1.2, 1])
with left:
    fig = px.histogram(
        scored,
        x="churn_probability",
        nbins=38,
        color_discrete_sequence=["#2563eb"],
        title="Risk Distribution",
    )
    fig.add_vline(x=metrics["threshold"], line_width=3, line_color="#dc2626")
    st.plotly_chart(fig, use_container_width=True)

with right:
    fig = px.bar(
        importance.sort_values("importance"),
        x="importance",
        y="driver",
        orientation="h",
        color_discrete_sequence=["#0f766e"],
        title="Top Risk Drivers",
        labels={"driver": "Driver", "importance": "Importance"},
    )
    st.plotly_chart(fig, use_container_width=True)

play_value = (
    queue.groupby("retention_play", as_index=False)["expected_saved_arr"]
    .sum()
    .sort_values("expected_saved_arr", ascending=False)
)
fig = px.bar(
    play_value,
    x="expected_saved_arr",
    y="retention_play",
    orientation="h",
    color="expected_saved_arr",
    color_continuous_scale="Viridis",
    title="Expected ARR Recovery by Retention Play",
)
st.plotly_chart(fig, use_container_width=True)

st.subheader("Priority Save Queue")
st.dataframe(
    queue[
        [
            "customer_id",
            "segment",
            "plan_tier",
            "monthly_recurring_revenue",
            "churn_probability",
            "expected_revenue_at_risk",
            "retention_play",
            "expected_saved_arr",
        ]
    ].head(50),
    use_container_width=True,
    hide_index=True,
)
