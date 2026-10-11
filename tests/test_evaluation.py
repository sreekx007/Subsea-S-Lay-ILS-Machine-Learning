import pytest

from subsea_ml.evaluation import regression_metrics


def test_perfect_predictions_have_expected_metrics():
    metrics = regression_metrics([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])

    assert metrics["r2"] == pytest.approx(1.0)
    assert metrics["mae"] == pytest.approx(0.0)
    assert metrics["rmse"] == pytest.approx(0.0)
    assert metrics["nrmse_range"] == pytest.approx(0.0)
