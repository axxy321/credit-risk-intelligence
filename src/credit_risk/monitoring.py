from __future__ import annotations

import numpy as np
import pandas as pd

from credit_risk.config import NUMERIC_FEATURES


def population_stability_index(
    expected: pd.Series,
    actual: pd.Series,
    buckets: int = 10,
) -> float:
    quantiles = np.linspace(0, 1, buckets + 1)
    breakpoints = np.unique(np.quantile(expected.dropna(), quantiles))
    if len(breakpoints) < 3:
        return 0.0

    expected_counts, _ = np.histogram(expected, bins=breakpoints)
    actual_counts, _ = np.histogram(actual, bins=breakpoints)
    expected_share = np.maximum(expected_counts / max(expected_counts.sum(), 1), 0.0001)
    actual_share = np.maximum(actual_counts / max(actual_counts.sum(), 1), 0.0001)
    psi = np.sum((actual_share - expected_share) * np.log(actual_share / expected_share))
    return float(psi)


def drift_report(reference: pd.DataFrame, current: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for feature in NUMERIC_FEATURES:
        psi = population_stability_index(reference[feature], current[feature])
        rows.append(
            {
                "feature": feature,
                "psi": round(psi, 4),
                "status": "alert" if psi >= 0.25 else "watch" if psi >= 0.10 else "stable",
            }
        )
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)

