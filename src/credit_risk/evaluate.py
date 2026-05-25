from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

from credit_risk.config import FEATURES, RANDOM_SEED, TARGET
from credit_risk.metrics import classification_metrics
from credit_risk.monitoring import drift_report


def evaluate(data_path: Path, model_path: Path, reports_dir: Path) -> dict[str, object]:
    data = pd.read_csv(data_path)
    x = data[FEATURES]
    y = data[TARGET]
    _, x_test, _, y_test = train_test_split(
        x, y, test_size=0.25, stratify=y, random_state=RANDOM_SEED
    )
    artifact = joblib.load(model_path)
    probabilities = artifact["model"].predict_proba(x_test)[:, 1]
    metrics = classification_metrics(y_test.to_numpy(), probabilities, artifact["threshold"])

    simulated_current = x_test.copy()
    simulated_current["debt_to_income"] = (simulated_current["debt_to_income"] * 1.55).clip(0, 0.95)
    simulated_current["revolving_utilization"] = (
        simulated_current["revolving_utilization"] * 1.45
    ).clip(0, 0.99)
    simulated_current["loan_to_income"] = (simulated_current["loan_to_income"] * 1.35).clip(0, 3)
    drift = drift_report(x, simulated_current)

    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "evaluation.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (reports_dir / "drift_report.json").write_text(
        json.dumps(drift.to_dict(orient="records"), indent=2),
        encoding="utf-8",
    )
    drift.to_csv(reports_dir / "drift_report.csv", index=False)
    return {"metrics": metrics, "drift": drift.to_dict(orient="records")}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate model and produce monitoring report.")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()
    print(json.dumps(evaluate(args.data, args.model_path, args.reports_dir), indent=2))


if __name__ == "__main__":
    main()
