import json
from pathlib import Path
import pytest
import pandas as pd
from mlops import monitoring
from mlops.pipeline_gates import data_quality_gate


def test_data_gate_passes_and_constant_fixture_fails():
    assert data_quality_gate().passed
    data = pd.read_csv("data/train.csv")
    data["distance_km"] = 1.0
    result = data_quality_gate(data)
    assert not result.passed and "constant" in result.reason


def test_monitoring_jsonl_is_safe(tmp_path):
    path = tmp_path / "predictions.jsonl"
    monitoring.log_prediction(
        model_version="v1",
        endpoint="/predict/eta",
        prediction=42.0,
        confidence=1.0,
        latency_ms=5.5,
        log_path=path,
    )
    record = json.loads(path.read_text())
    assert {
        "timestamp",
        "model_version",
        "endpoint",
        "prediction",
        "confidence",
        "latency_ms",
    } == set(record)
    assert "restaurant_id" not in record
    assert "request" not in record
    assert "customer_id" not in record


def test_metrics_last_100_and_percentiles():
    monitoring.reset_metrics()
    for i in range(105):
        monitoring.record_prediction(flagged=i >= 95, latency_ms=float(i))

    summary = monitoring.metrics_summary()
    assert summary["total_predictions"] == 105
    assert summary["cancellation_flagged_share_last_100"] == 0.1
    assert summary["latency_ms"] == {
        "p50": 52.0,
        "p95": 98.8,
        "p99": 102.96,
    }


def test_mixed_eta_and_cancellation_traffic_tracks_flags_only_for_cancellation():
    monitoring.reset_metrics()
    monitoring.record_prediction(latency_ms=2.0)
    monitoring.record_prediction(flagged=True, latency_ms=3.0)
    monitoring.record_prediction(latency_ms=4.0)
    monitoring.record_prediction(flagged=False, latency_ms=5.0)

    summary = monitoring.metrics_summary()
    assert summary["total_predictions"] == 4
    assert summary["cancellation_flagged_share_last_100"] == 0.5
    assert summary["latency_ms"]["p50"] == 3.5


def test_monitoring_errors_do_not_count_as_successful_predictions():
    monitoring.reset_metrics()

    monitoring.record_prediction(error=True)

    summary = monitoring.metrics_summary()
    assert summary["total_prediction_errors"] == 1
    assert summary["total_predictions"] == 0
    assert summary["latency_ms"] == {
        "p50": None,
        "p95": None,
        "p99": None,
    }


def test_data_gate_uses_configurable_minority_threshold():
    # The current training-data minority share is approximately 6.5%.
    assert data_quality_gate(min_minority_share=0.05).passed
    assert not data_quality_gate(min_minority_share=0.07).passed


@pytest.mark.parametrize("threshold", [0, -0.01, 0.51, 1])
def test_data_gate_rejects_invalid_minority_threshold(threshold):
    with pytest.raises(ValueError):
        data_quality_gate(min_minority_share=threshold)
