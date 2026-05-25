from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split

from credit_risk.config import FEATURES, RANDOM_SEED, TARGET
from credit_risk.explain import feature_importance
from credit_risk.metrics import choose_threshold, classification_metrics
from credit_risk.pipeline import build_model_pipeline


def train(data_path: Path, model_dir: Path, reports_dir: Path) -> dict[str, object]:
    data = pd.read_csv(data_path)
    x = data[FEATURES]
    y = data[TARGET]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, stratify=y, random_state=RANDOM_SEED
    )

    model = build_model_pipeline()
    model.fit(x_train, y_train)
    probabilities = model.predict_proba(x_test)[:, 1]
    threshold = choose_threshold(y_test.to_numpy(), probabilities)
    metrics = classification_metrics(y_test.to_numpy(), probabilities, threshold)

    model_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    artifact = {
        "model": model,
        "threshold": threshold,
        "features": FEATURES,
        "metrics": metrics,
    }
    joblib.dump(artifact, model_dir / "credit_risk_model.joblib")

    (reports_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    importance = feature_importance(model)
    importance.to_csv(reports_dir / "feature_importance.csv", index=False)

    top_importance = importance.head(12).sort_values("absolute_importance")
    plt.figure(figsize=(9, 6))
    plt.barh(top_importance["feature"], top_importance["absolute_importance"], color="#2563eb")
    plt.title("Top Credit Risk Model Drivers")
    plt.xlabel("Absolute logistic coefficient")
    plt.tight_layout()
    plt.savefig(figures_dir / "feature_importance.png", dpi=180)
    plt.close()

    x_test.assign(defaulted=y_test.to_numpy()).to_csv(reports_dir / "holdout_sample.csv", index=False)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train credit default risk model.")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()
    metrics = train(args.data, args.model_dir, args.reports_dir)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

