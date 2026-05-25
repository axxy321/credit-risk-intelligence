from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def choose_threshold(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    thresholds = np.linspace(0.20, 0.80, 121)
    scores = [f1_score(y_true, probabilities >= threshold) for threshold in thresholds]
    return float(thresholds[int(np.argmax(scores))])


def classification_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, object]:
    predictions = probabilities >= threshold
    matrix = confusion_matrix(y_true, predictions)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, probabilities)), 4),
        "average_precision": round(float(average_precision_score(y_true, probabilities)), 4),
        "threshold": round(float(threshold), 4),
        "precision": round(float(precision_score(y_true, predictions)), 4),
        "recall": round(float(recall_score(y_true, predictions)), 4),
        "f1": round(float(f1_score(y_true, predictions)), 4),
        "confusion_matrix": matrix.tolist(),
        "default_rate": round(float(np.mean(y_true)), 4),
    }

