"""Independent release gates for the saved Part B models."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_TRANSFORMED_FEATURES = {"eta": 35, "cancel": 30}
BASELINE_RMSE = 14.749624


@dataclass(frozen=True)
class GateResult:
    name: str
    passed: bool
    reason: str

    def __bool__(self) -> bool:
        return self.passed


def _models():
    return joblib.load(ROOT / "models/eta_pipeline.joblib"), joblib.load(ROOT / "models/cancel_pipeline.joblib")


def _features(pipeline, frame: pd.DataFrame) -> np.ndarray:
    built = pipeline.named_steps["feature_builder"].transform(frame)
    transformed = pipeline.named_steps["preprocess"].transform(built)
    return np.asarray(transformed)


def data_quality_gate(frame: pd.DataFrame | None = None) -> GateResult:
    data = pd.read_csv(ROOT / "data/train.csv") if frame is None else frame.copy()
    required = ["restaurant_id", "order_ts", "city", "weather", "payment_mode", "items", "order_value_inr", "distance_km", "promo_used", "cancelled"]
    if data["cancelled"].isna().any():
        return GateResult("data-quality", False, "cancelled target contains missing values")
    if set(data["cancelled"].unique()) - {0, 1}:
        return GateResult("data-quality", False, "cancelled target is not binary")
    eta, cancel = _models()
    transformed = {"eta": _features(eta, data), "cancel": _features(cancel, data)}
    for name, matrix in transformed.items():
        if matrix.shape[1] != EXPECTED_TRANSFORMED_FEATURES[name]:
            return GateResult("data-quality", False, f"{name} has {matrix.shape[1]} transformed features; expected {EXPECTED_TRANSFORMED_FEATURES[name]}")
        if np.isnan(matrix).any():
            return GateResult("data-quality", False, f"{name} contains missing values after pipeline imputation")
        if np.any(np.nanstd(matrix, axis=0) == 0):
            return GateResult("data-quality", False, f"{name} contains a constant model feature")
    minority = float(data["cancelled"].mean())
    if min(minority, 1 - minority) < 0.05:
        return GateResult("data-quality", False, f"minority-class share {min(minority, 1-minority):.3f} is below 5%")
    return GateResult("data-quality", True, f"binary target, no post-imputation missing values, expected feature counts, no constants, minority share {min(minority, 1-minority):.3f}")


def model_performance_gate() -> GateResult:
    data = pd.read_csv(ROOT / "data/test.csv")
    eta, cancel = _models()
    eta_pred = eta.predict(data)
    cancel_prob = cancel.predict_proba(data)[:, list(cancel.classes_).index(1)]
    rmse = float(mean_squared_error(data["delivery_time_min"], eta_pred) ** 0.5)
    rate = float(data["cancelled"].mean())
    pr_auc = float(average_precision_score(data["cancelled"], cancel_prob))
    if rmse > BASELINE_RMSE * 0.70:
        return GateResult("model-performance", False, f"ETA RMSE {rmse:.6f} does not meet 30% reduction target")
    if pr_auc < 2 * rate:
        return GateResult("model-performance", False, f"cancellation PR-AUC {pr_auc:.6f} is below 2x positive rate {2*rate:.6f}")
    if np.isnan(cancel_prob).any():
        return GateResult("model-performance", False, "cancellation probabilities contain NaN")
    return GateResult("model-performance", True, f"ETA RMSE {rmse:.6f}; cancellation PR-AUC {pr_auc:.6f} vs target {2*rate:.6f}; no NaN probabilities")


def output_validation_gate() -> GateResult:
    data = pd.read_csv(ROOT / "data/test.csv")
    eta, cancel = _models()
    eta_pred = eta.predict(data)
    labels = cancel.predict(data)
    if not set(labels).issubset({0, 1}):
        return GateResult("output-validation", False, "cancellation labels are not binary")
    if not np.all(np.asarray(eta_pred) > 0):
        return GateResult("output-validation", False, "ETA predictions are not strictly positive")
    return GateResult("output-validation", True, "cancellation labels are binary and ETA predictions are strictly positive")


def run_all(*, data: pd.DataFrame | None = None) -> list[GateResult]:
    return [data_quality_gate(data), model_performance_gate(), output_validation_gate()]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fail-constant-feature", action="store_true", help="demonstrate a failing data gate without changing source data")
    args = parser.parse_args()
    data = pd.read_csv(ROOT / "data/train.csv")
    if args.fail_constant_feature:
        data["distance_km"] = 1.0
    results = run_all(data=data if args.fail_constant_feature else None)
    for result in results:
        print(f"{result.name}: {'PASS' if result.passed else 'FAIL'} — {result.reason}")
    return 0 if all(result.passed for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
