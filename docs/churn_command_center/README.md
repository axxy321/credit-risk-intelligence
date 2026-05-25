# SaaS Churn Command Center

![Executive snapshot](../../reports/churn_command_center/figures/executive_snapshot.png)

This project predicts which SaaS customers are most likely to churn in the next 30 days, estimates annual recurring revenue at risk, and recommends the best retention play for each high-risk account.

## What Makes It Impressive Fast

- Revenue-first modeling: ranks customers by churn probability and ARR exposure.
- Actionable recommendations: maps each account to a concrete retention play.
- Executive dashboard: KPIs, risk distribution, model drivers, and save queue.
- Production-style pipeline: reproducible data generation, model training, model artifact, reports, tests, and Streamlit app.

## Results From Included Run

- ROC-AUC: generated in `reports/churn_command_center/metrics.json`
- Revenue at risk: generated in `reports/churn_command_center/metrics.json`
- Expected saved ARR: generated in `reports/churn_command_center/metrics.json`
- Priority queue: `reports/churn_command_center/retention_queue.csv`

## Run It

```bash
make churn
streamlit run src/churn_command/dashboard.py
```

## Interview Talking Points

- Turned a model score into a retention operating system, not just a prediction.
- Used model outputs to quantify financial impact and prioritize human effort.
- Designed explanations and retention plays so business teams can act on the results.
- Built the structure like a production project: package code, tests, reports, saved artifacts, and dashboard.

