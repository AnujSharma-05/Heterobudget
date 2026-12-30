import pytest

from heterobudget.evaluation.aggregation import aggregate, aggregate_by


def test_aggregation_reports_mean_sample_std_and_count():
    records = [
        {"status": "success", "test_metric": 0.2, "dataset": "A"},
        {"status": "success", "test_metric": 0.8, "dataset": "A"},
        {"status": "failed", "test_metric": 1.0, "dataset": "A"},
    ]
    summary = aggregate(records, "test_metric")
    assert summary["count"] == 2
    assert summary["mean"] == pytest.approx(0.5)
    assert summary["std"] == pytest.approx(0.4242640687)
    assert aggregate_by(records, "dataset", "test_metric")["A"] == summary


def test_aggregation_does_not_turn_missing_data_into_zero():
    summary = aggregate([{"status": "failed"}], "test_metric")
    assert summary == {"mean": None, "std": None, "count": 0}
