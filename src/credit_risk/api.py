from __future__ import annotations

from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from credit_risk.config import FEATURES, MODEL_PATH
from credit_risk.explain import local_risk_drivers


class LoanApplication(BaseModel):
    age: int = Field(ge=18, le=90)
    annual_income: float = Field(gt=0)
    employment_length_years: float = Field(ge=0, le=60)
    debt_to_income: float = Field(ge=0, le=1.5)
    credit_history_years: float = Field(ge=0, le=70)
    num_open_credit_lines: int = Field(ge=0, le=80)
    num_late_payments_12m: int = Field(ge=0, le=60)
    revolving_utilization: float = Field(ge=0, le=1.5)
    loan_amount: float = Field(gt=0)
    loan_purpose: Literal[
        "debt_consolidation",
        "home_improvement",
        "medical",
        "small_business",
        "major_purchase",
        "education",
    ]
    home_ownership: Literal["rent", "mortgage", "own"]
    state: str = Field(min_length=2, max_length=2)

    def to_frame(self) -> pd.DataFrame:
        payload = self.model_dump()
        payload["loan_to_income"] = payload["loan_amount"] / payload["annual_income"]
        return pd.DataFrame([payload])[FEATURES]


app = FastAPI(
    title="Credit Risk Intelligence API",
    version="0.1.0",
    description="Scores loan default risk and returns decision explanations.",
)


def load_artifact(path: Path = MODEL_PATH) -> dict:
    if not path.exists():
        raise HTTPException(status_code=503, detail="Model artifact not found. Run `make train` first.")
    return joblib.load(path)


def risk_band(probability: float) -> str:
    if probability >= 0.65:
        return "high"
    if probability >= 0.35:
        return "medium"
    return "low"


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
def predict(application: LoanApplication) -> dict[str, object]:
    artifact = load_artifact()
    frame = application.to_frame()
    probability = float(artifact["model"].predict_proba(frame)[:, 1][0])
    threshold = float(artifact["threshold"])
    return {
        "default_probability": round(probability, 4),
        "risk_band": risk_band(probability),
        "decision": "review" if probability >= threshold else "approve",
        "threshold": round(threshold, 4),
        "top_risk_drivers": local_risk_drivers(artifact["model"], frame),
    }

