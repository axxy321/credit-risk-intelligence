from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import train_test_split

from churn_command.config import FEATURES, RANDOM_SEED, TARGET
from churn_command.insights import build_retention_queue, feature_importance, portfolio_summary
from churn_command.pipeline import build_churn_pipeline


def threshold_for_precision(y_true, probabilities, minimum_precision: float = 0.55) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    candidates = [
        (float(threshold), float(rec))
        for threshold, prec, rec in zip(thresholds, precision[:-1], recall[:-1], strict=False)
        if prec >= minimum_precision
    ]
    if not candidates:
        return 0.5
    return sorted(candidates, key=lambda item: item[1], reverse=True)[0][0]


def train(data_path: Path, model_dir: Path, reports_dir: Path) -> dict[str, object]:
    data = pd.read_csv(data_path)
    x_train, x_test, y_train, y_test = train_test_split(
        data[FEATURES],
        data[TARGET],
        test_size=0.25,
        stratify=data[TARGET],
        random_state=RANDOM_SEED,
    )
    model = build_churn_pipeline()
    model.fit(x_train, y_train)

    probabilities = model.predict_proba(x_test)[:, 1]
    threshold = threshold_for_precision(y_test, probabilities)
    predictions = probabilities >= threshold

    holdout = x_test.copy()
    holdout["customer_id"] = data.loc[x_test.index, "customer_id"]
    holdout["actual_churned_next_30d"] = y_test.to_numpy()
    holdout["churn_probability"] = probabilities
    holdout["predicted_high_risk"] = predictions

    queue = build_retention_queue(holdout)
    summary = portfolio_summary(holdout, queue)
    metrics = {
        "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 4),
        "average_precision": round(float(average_precision_score(y_test, probabilities)), 4),
        "threshold": round(float(threshold), 4),
        "precision_at_threshold": round(float((y_test[predictions] == 1).mean()), 4),
        "recall_at_threshold": round(float(predictions[y_test == 1].mean()), 4),
        **summary,
    }

    model_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"model": model, "threshold": threshold, "features": FEATURES, "metrics": metrics},
        model_dir / "churn_command_model.joblib",
    )
    (reports_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    feature_importance(model).to_csv(reports_dir / "feature_importance.csv", index=False)
    holdout.sort_values("churn_probability", ascending=False).to_csv(
        reports_dir / "scored_customers.csv", index=False
    )
    queue.to_csv(reports_dir / "retention_queue.csv", index=False)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SaaS churn command center model.")
    parser.add_argument("--data", type=Path, default=Path("data/churn/saas_customers.csv"))
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports/churn_command_center"))
    args = parser.parse_args()
    print(json.dumps(train(args.data, args.model_dir, args.reports_dir), indent=2))


if __name__ == "__main__":
    main()

