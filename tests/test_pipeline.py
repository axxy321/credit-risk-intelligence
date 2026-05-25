from sklearn.model_selection import train_test_split

from credit_risk.config import FEATURES, TARGET
from credit_risk.data import generate_credit_data
from credit_risk.metrics import choose_threshold
from credit_risk.pipeline import build_model_pipeline


def test_pipeline_trains_and_scores_probabilities():
    data = generate_credit_data(rows=700, seed=11)
    x_train, x_test, y_train, y_test = train_test_split(
        data[FEATURES], data[TARGET], test_size=0.25, random_state=11, stratify=data[TARGET]
    )
    model = build_model_pipeline()
    model.fit(x_train, y_train)
    probabilities = model.predict_proba(x_test)[:, 1]
    threshold = choose_threshold(y_test.to_numpy(), probabilities)

    assert len(probabilities) == len(x_test)
    assert probabilities.min() >= 0
    assert probabilities.max() <= 1
    assert 0.2 <= threshold <= 0.8

