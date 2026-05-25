# Credit Risk Intelligence Platform

An end-to-end, production-style data science project that predicts loan default risk, explains model decisions, exposes a scoring API, and monitors data drift. It is designed as a portfolio showcase for data scientist roles requiring statistics, data handling, modeling, visualization, programming, and data cleaning.

## Second Showcase Project

This repo now also includes a more visual, recruiter-friendly project: **SaaS Churn Command Center**.

![SaaS churn executive snapshot](reports/churn_command_center/figures/executive_snapshot.png)

Open the full project notes here: [docs/churn_command_center/README.md](docs/churn_command_center/README.md)

Run it with:

```bash
make churn
make churn-dashboard
```

## Why This Project Stands Out

- **Business problem:** prioritize loan applications by probability of default and expected financial risk.
- **Reproducible ML pipeline:** synthetic-but-realistic data generation, preprocessing, model selection, evaluation, model persistence, and report artifacts.
- **Production interface:** FastAPI endpoint for single-application scoring with model metadata and risk bands.
- **Explainability:** feature importance report and local risk drivers for every prediction.
- **Monitoring:** population stability index checks to detect input drift before model quality silently degrades.
- **Portfolio-ready documentation:** clean structure, tests, CLI commands, and deployable app surfaces.

## Project Structure

```text
.
├── data/                 # Raw and processed datasets
├── models/               # Serialized trained pipeline
├── reports/              # Metrics, drift, and feature importance artifacts
├── src/credit_risk/      # Production Python package
├── tests/                # Unit and smoke tests
├── .github/workflows/    # CI workflow
├── Makefile              # Common project commands
└── README.md
```

## Quickstart

```bash
python3 -m pip install -e ".[dev]"
make all
```

Run the API:

```bash
make api
```

Example scoring request:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d @docs/sample_request.json
```

Run the dashboard:

```bash
make dashboard
```

## Model Card

**Target:** `defaulted`, a binary indicator that a borrower defaults within the simulated observation period.

**Primary metric:** ROC-AUC, because ranking risk is more important than fixed-threshold accuracy in underwriting queues.

**Secondary metrics:** average precision, precision, recall, F1, and confusion matrix at the selected threshold.

**Risk controls included:**

- Explicit train/test split with stratification.
- Categorical preprocessing with unknown-category handling.
- Numeric median imputation and scaling.
- Class-balanced logistic regression baseline suitable for explanation and audit.
- Drift monitoring on production-like batches using PSI.

## Current Results

The included run produces:

- **ROC-AUC:** 0.7727
- **Average precision:** 0.5170
- **Recall at selected threshold:** 0.5237
- **Detected drift alerts:** debt-to-income, loan-to-income, and revolving utilization

Open:

- `reports/metrics.json` for model quality.
- `reports/feature_importance.csv` for global explanations.
- `reports/drift_report.json` for monitoring output.
- `reports/figures/feature_importance.png` for a portfolio-friendly visual.

## Suggested Talking Points

- How the target was generated from realistic credit risk relationships without using private data.
- Why a transparent baseline can be more production-appropriate than an opaque leaderboard model.
- How API validation, explainability, and drift monitoring turn a notebook model into an operational system.
- How you would extend this with real bureau data, fairness audits, calibration, model registry, and batch scoring.
