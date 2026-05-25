from credit_risk.config import FEATURES, TARGET
from credit_risk.data import generate_credit_data


def test_generated_data_has_expected_schema_and_target_signal():
    data = generate_credit_data(rows=500, seed=7)
    assert set(FEATURES + [TARGET]).issubset(data.columns)
    assert data[TARGET].between(0, 1).all()
    assert 0.05 < data[TARGET].mean() < 0.95
    assert (data["loan_to_income"] > 0).all()

