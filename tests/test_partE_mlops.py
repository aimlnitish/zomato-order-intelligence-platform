import json
from pathlib import Path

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
    monitoring.log_prediction(model_version="v1", endpoint="/predict/eta", prediction=42.0, confidence=1.0, latency_ms=5.5, log_path=path)
    record = json.loads(path.read_text())
    assert {"timestamp", "model_version", "endpoint", "prediction", "confidence", "latency_ms"} == set(record)
    assert "restaurant_id" not in record and "request" not in record and "customer_id" not in record


def test_metrics_last_100_and_percentiles():
    monitoring.reset_metrics()
    for i in range(105):
        monitoring.record_prediction(flagged=i >= 95, latency_ms=float(i))
    summary = monitoring.metrics_summary()
    assert summary["total_predictions"] == 105
    assert summary["cancellation_flagged_share_last_100"] == 0.1
    assert summary["latency_ms"] == {"p50": 52.0, "p95": 98.8, "p99": 102.96}
