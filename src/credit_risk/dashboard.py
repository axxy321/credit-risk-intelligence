from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"

st.set_page_config(page_title="Credit Risk Intelligence", layout="wide")
st.title("Credit Risk Intelligence Platform")

metrics_path = REPORTS / "metrics.json"
importance_path = REPORTS / "feature_importance.csv"
drift_path = REPORTS / "drift_report.csv"

if not metrics_path.exists():
    st.warning("Run `make all` first to generate model reports.")
    st.stop()

metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
left, mid, right = st.columns(3)
left.metric("ROC-AUC", metrics["roc_auc"])
mid.metric("Average Precision", metrics["average_precision"])
right.metric("Recall", metrics["recall"])

st.subheader("Global Risk Drivers")
importance = pd.read_csv(importance_path).head(15)
st.bar_chart(importance.set_index("feature")["absolute_importance"])

st.subheader("Monitoring Snapshot")
if drift_path.exists():
    drift = pd.read_csv(drift_path)
    st.dataframe(drift, use_container_width=True, hide_index=True)
else:
    st.info("Run `make evaluate` to generate drift monitoring results.")

st.subheader("Confusion Matrix")
st.write(pd.DataFrame(metrics["confusion_matrix"], index=["Actual 0", "Actual 1"], columns=["Pred 0", "Pred 1"]))

