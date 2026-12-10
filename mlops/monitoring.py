"""Privacy-conscious prediction logging and in-process monitoring."""

from __future__ import annotations

import json
import statistics
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any

_lock = Lock()
_total_predictions = 0
_total_errors = 0
_recent_flags: deque[bool] = deque(maxlen=100)
_latencies: list[float] = []


def log_prediction(*, model_version: str, endpoint: str, prediction: Any,
                   confidence: float, latency_ms: float,
                   log_path: str | Path = "logs/predictions.jsonl") -> None:
    """Append one safe prediction event; callers must pass derived values only."""
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_version": str(model_version),
        "endpoint": str(endpoint),
        "prediction": prediction,
        "confidence": float(confidence),
        "latency_ms": float(latency_ms),
    }
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _lock:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, separators=(",", ":")) + "\n")


def record_prediction(
    *,
    flagged: bool | None = None,
    latency_ms: float = 0.0,
    error: bool = False,
) -> None:
    global _total_predictions, _total_errors

    with _lock:
        if error:
            _total_errors += 1
            return

        _total_predictions += 1
        if flagged is not None:
            _recent_flags.append(bool(flagged))
        _latencies.append(float(latency_ms))


def reset_metrics() -> None:
    global _total_predictions, _total_errors
    with _lock:
        _total_predictions = 0
        _total_errors = 0
        _recent_flags.clear()
        _latencies.clear()


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    return float(statistics.quantiles(values, n=100, method="inclusive")[int(percentile) - 1]) if len(values) > 1 else float(values[0])


def metrics_summary() -> dict[str, Any]:
    with _lock:
        latencies = list(_latencies)
        flags = list(_recent_flags)
        return {
            "total_predictions": _total_predictions,
            "total_prediction_errors": _total_errors,
            "cancellation_flagged_share_last_100": (sum(flags) / len(flags)) if flags else 0.0,
            "latency_ms": {"p50": _percentile(latencies, 50), "p95": _percentile(latencies, 95), "p99": _percentile(latencies, 99)},
        }
