from __future__ import annotations

import pandas as pd


def feature_importance(model) -> pd.DataFrame:
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]
    names = preprocessor.get_feature_names_out()
    coefficients = classifier.coef_[0]
    importance = pd.DataFrame(
        {
            "feature": names,
            "coefficient": coefficients,
            "absolute_importance": abs(coefficients),
        }
    )
    return importance.sort_values("absolute_importance", ascending=False).reset_index(drop=True)


def local_risk_drivers(model, row: pd.DataFrame, top_n: int = 5) -> list[dict[str, float | str]]:
    transformed = model.named_steps["preprocessor"].transform(row)
    dense_values = transformed.toarray()[0] if hasattr(transformed, "toarray") else transformed[0]
    coefficients = model.named_steps["classifier"].coef_[0]
    names = model.named_steps["preprocessor"].get_feature_names_out()
    contributions = dense_values * coefficients
    drivers = pd.DataFrame({"feature": names, "contribution": contributions})
    drivers["absolute_contribution"] = drivers["contribution"].abs()
    top = drivers.sort_values("absolute_contribution", ascending=False).head(top_n)
    return [
        {"feature": str(item.feature), "contribution": round(float(item.contribution), 4)}
        for item in top.itertuples(index=False)
    ]

