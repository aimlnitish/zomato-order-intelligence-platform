"""Part B Stage 2 Task 16: fit and validate the final cancellation pipeline."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FunctionTransformer, Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features import build_features  # noqa: E402

SEED = 42
ARTIFACT = ROOT / "models" / "cancel_pipeline.joblib"
REPORT = ROOT / "reports" / "partB_cancel_risk.md"
THRESHOLD_ARTIFACT = ROOT / "models" / "cancel_threshold.json"
NUMERIC = ["items", "order_value_inr", "distance_km", "promo_used", "rating", "avg_prep_min", "price_tier", "order_hour", "is_peak_hour", "hour_sin", "hour_cos", "restaurant_frequency", "distance_rain_interaction"]
CATEGORICAL = ["city", "weather", "payment_mode", "cuisine", "distance_band"]
PROHIBITED = {"cancelled", "refund_issued", "delivery_time_min", "order_id", "customer_id", "prep_time_min", "rider_load", "is_value_outlier"}


def _preprocessor() -> ColumnTransformer:
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    categorical = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore"))])
    return ColumnTransformer([
        ("num", numeric, NUMERIC),
        ("cat", categorical, CATEGORICAL),
    ], remainder="drop")


def _pipeline(freq_counts: dict[int, int]) -> Pipeline:
    return Pipeline([
        ("feature_builder", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts}, validate=False)),
        ("preprocess", _preprocessor()),
        ("model", LogisticRegression()),
    ])


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _report_table(rows: list[list[object]], headers: list[str]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    return "\n".join(lines)


def main() -> None:
    np.random.seed(SEED)
    train = pd.read_csv(ROOT / "data" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv")
    x_train = train.drop(columns=["cancelled"])
    y_train = train["cancelled"]
    x_test = test.drop(columns=["cancelled"])
    freq_counts = x_train["restaurant_id"].value_counts().to_dict()

    engineered_probe = build_features(x_train, freq_counts)
    assert not PROHIBITED.intersection(engineered_probe.columns), "A prohibited field entered the leak-free feature frame"
    assert "cancelled" not in x_train.columns

    pipeline = _pipeline(freq_counts)
    pipeline.fit(x_train, y_train)
    sample = x_test.iloc[:5]
    original_probabilities = pipeline.predict_proba(sample)[:, 1]
    ARTIFACT.parent.mkdir(exist_ok=True)
    joblib.dump(pipeline, ARTIFACT)

    loaded = joblib.load(ARTIFACT)
    assert isinstance(loaded, Pipeline)
    assert list(loaded.named_steps) == ["feature_builder", "preprocess", "model"]
    assert isinstance(loaded.named_steps["feature_builder"], FunctionTransformer)
    assert loaded.named_steps["feature_builder"].func is build_features
    assert isinstance(loaded.named_steps["model"], LogisticRegression)
    assert hasattr(loaded.named_steps["model"], "coef_")
    assert list(loaded.named_steps["model"].classes_) == [0, 1]

    size_bytes = ARTIFACT.stat().st_size
    size_mb = size_bytes / (1024 * 1024)
    assert size_bytes < 25 * 1024 * 1024
    checksum = _sha256(ARTIFACT)

    probabilities = loaded.predict_proba(sample)[:, 1]
    assert np.allclose(original_probabilities, probabilities, rtol=0, atol=1e-12)
    predicted = loaded.predict(sample)
    threshold_predicted = (probabilities >= 0.5).astype(int)
    assert np.isfinite(probabilities).all() and ((probabilities >= 0) & (probabilities <= 1)).all()
    assert np.array_equal(predicted, threshold_predicted)
    threshold_data = json.loads(THRESHOLD_ARTIFACT.read_text(encoding="utf-8"))
    assert float(threshold_data["threshold"]) == 0.10

    rows = []
    for order_id, actual, label, probability in zip(test.iloc[:5]["order_id"], test.iloc[:5]["cancelled"], predicted, probabilities):
        rows.append([order_id, int(actual), int(label), f"{probability:.6f}"])
    print(f"Saved fitted pipeline: {ARTIFACT}")
    print(f"Pipeline steps: {list(loaded.named_steps)}")
    print(f"Artifact size: {size_bytes} bytes ({size_mb:.6f} MB)")
    print(f"SHA-256: {checksum}")
    print("Five loaded-artifact predictions:")
    for row in rows:
        print(f"order_id={row[0]} actual={row[1]} predicted={row[2]} probability={row[3]}")
    print("Threshold artifact verified at 0.10; estimator predictions remain at threshold 0.5.")

    existing = REPORT.read_text(encoding="utf-8")
    # This matches the actual level-2 heading in the report.
    marker = "\n## Task 16 — Final cancellation pipeline artifact\n"
    if marker in existing:
        existing = existing.split(marker, 1)[0].rstrip() + "\n"
    report = existing + f'''\n## Task 16 — Final cancellation pipeline artifact

The selected model is **Default Logistic Regression**. The complete feature-engineering, preprocessing, and model pipeline was fitted on all {len(train)} training rows using the existing Part A split. The saved pipeline retains the training-derived restaurant frequency mapping.

Pipeline steps, in order:

{_report_table([[1, "feature_builder", "FunctionTransformer(build_features, validate=False)"], [2, "preprocess", "ColumnTransformer: median imputation + StandardScaler; most-frequent imputation + OneHotEncoder(drop=first, handle_unknown=ignore)"], [3, "model", "LogisticRegression()"]], ["Order", "Step", "Configuration"])}

`build_features` is the first pipeline step. The artifact is [models/cancel_pipeline.joblib](../models/cancel_pipeline.joblib), with size **{size_bytes} bytes ({size_mb:.6f} MB)** and SHA-256 **`{checksum}`**. It is strictly below the 25 MB requirement.

Loaded-artifact validation on the first five test rows:

{_report_table(rows, ["order_id", "actual cancelled", "predicted label", "probability"])}

All five loaded-artifact probabilities were finite and within [0, 1]. Loaded probabilities matched the original in-memory pipeline within absolute tolerance `1e-12` (`rtol=0`). Loaded `predict()` exactly matched `(predict_proba()[:, 1] >= 0.5)` for these rows. The threshold artifact remains `0.10` in `models/cancel_threshold.json` and was not modified. The estimator's normal `predict()` behavior uses threshold 0.5; the application layer must apply `models/cancel_threshold.json` for the cost-optimized business decision threshold of 0.10.
'''
    REPORT.write_text(report, encoding="utf-8")
    print(f"Updated Task 16 section in {REPORT}")


if __name__ == "__main__":
    main()
