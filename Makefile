.PHONY: data train evaluate test api dashboard churn churn-data churn-train churn-snapshot churn-dashboard all clean

export PYTHONPATH := src
export MPLCONFIGDIR := .cache/matplotlib
export XDG_CACHE_HOME := .cache

all: data train evaluate test

data:
	python3 -m credit_risk.data --rows 12000 --output data/raw/loan_applications.csv

train:
	python3 -m credit_risk.train --data data/raw/loan_applications.csv --model-dir models --reports-dir reports

evaluate:
	python3 -m credit_risk.evaluate --data data/raw/loan_applications.csv --model-path models/credit_risk_model.joblib --reports-dir reports

test:
	pytest -q

api:
	uvicorn credit_risk.api:app --reload --host 0.0.0.0 --port 8000

dashboard:
	streamlit run src/credit_risk/dashboard.py

churn: churn-data churn-train churn-snapshot test

churn-data:
	python3 -m churn_command.data --rows 15000 --output data/churn/saas_customers.csv

churn-train:
	python3 -m churn_command.train --data data/churn/saas_customers.csv --model-dir models --reports-dir reports/churn_command_center

churn-snapshot:
	python3 -m churn_command.snapshot --reports-dir reports/churn_command_center --output reports/churn_command_center/figures/executive_snapshot.png

churn-dashboard:
	streamlit run src/churn_command/dashboard.py

clean:
	rm -rf data/raw/*.csv data/processed/*.csv data/churn/*.csv models/*.joblib reports/*.json reports/figures/*.png reports/churn_command_center/*.json reports/churn_command_center/*.csv reports/churn_command_center/figures/*.png
