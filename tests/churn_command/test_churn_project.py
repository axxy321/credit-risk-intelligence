from churn_command.config import FEATURES, TARGET
from churn_command.data import generate_saas_churn_data
from churn_command.insights import build_retention_queue
from churn_command.pipeline import build_churn_pipeline


def test_churn_data_has_business_signal():
    data = generate_saas_churn_data(rows=700, seed=4)
    assert set(FEATURES + [TARGET]).issubset(data.columns)
    assert 0.05 < data[TARGET].mean() < 0.95
    assert data["monthly_recurring_revenue"].gt(0).all()


def test_churn_pipeline_scores_and_builds_queue():
    data = generate_saas_churn_data(rows=800, seed=9)
    model = build_churn_pipeline()
    model.fit(data[FEATURES], data[TARGET])
    scored = data[FEATURES + ["customer_id"]].copy()
    scored["churn_probability"] = model.predict_proba(data[FEATURES])[:, 1]
    queue = build_retention_queue(scored, top_share=0.10)

    assert scored["churn_probability"].between(0, 1).all()
    assert len(queue) >= 25
    assert queue["expected_saved_arr"].ge(0).all()
