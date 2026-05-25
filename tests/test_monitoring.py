from credit_risk.data import generate_credit_data
from credit_risk.monitoring import drift_report


def test_drift_report_returns_status_for_numeric_features():
    reference = generate_credit_data(rows=500, seed=3)
    current = reference.copy()
    current["debt_to_income"] = (current["debt_to_income"] * 1.2).clip(0, 1)
    report = drift_report(reference, current)

    assert {"feature", "psi", "status"}.issubset(report.columns)
    assert not report.empty
    assert report["psi"].ge(0).all()

