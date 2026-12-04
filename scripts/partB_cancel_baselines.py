"""Part B Stage 2 Tasks 9-11: cancellation baselines and leakage demonstration."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import FunctionTransformer, Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features import build_features  # noqa: E402

SEED = 42
TARGET = "cancelled"
NUMERIC = [
    "items", "order_value_inr", "distance_km", "promo_used", "rating",
    "avg_prep_min", "price_tier", "order_hour", "is_peak_hour", "hour_sin",
    "hour_cos", "restaurant_frequency", "distance_rain_interaction",
]
CATEGORICAL = ["city", "weather", "payment_mode", "cuisine", "distance_band"]
PROHIBITED = ["cancelled", "refund_issued", "delivery_time_min", "order_id", "customer_id", "prep_time_min", "rider_load", "is_value_outlier"]


def _preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    return ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore"))]), categorical),
    ], remainder="drop")


def _leaky_features(df: pd.DataFrame, freq_counts: dict[int, int]) -> pd.DataFrame:
    features = build_features(df, freq_counts)
    return features.assign(
        refund_issued=pd.to_numeric(df["refund_issued"], errors="coerce").to_numpy(),
        delivery_time_min=pd.to_numeric(df["delivery_time_min"], errors="coerce").to_numpy(),
    )


def _pipeline(freq_counts: dict[int, int], model, leaky: bool = False) -> Pipeline:
    numeric = NUMERIC + (["refund_issued", "delivery_time_min"] if leaky else [])
    builder = _leaky_features if leaky else build_features
    return Pipeline([
        ("feature_builder", FunctionTransformer(builder, kw_args={"freq_counts": freq_counts}, validate=False)),
        ("preprocess", _preprocessor(numeric, CATEGORICAL)),
        ("model", model),
    ])


def _metrics(y_true: pd.Series, predicted: np.ndarray) -> dict[str, object]:
    matrix = confusion_matrix(y_true, predicted, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    manual_precision = tp / (tp + fp) if tp + fp else 0.0
    manual_recall = tp / (tp + fn) if tp + fn else 0.0
    manual_f1 = (2 * manual_precision * manual_recall / (manual_precision + manual_recall)) if manual_precision + manual_recall else 0.0
    values = {
        "matrix": matrix.tolist(), "precision": precision_score(y_true, predicted, zero_division=0),
        "recall": recall_score(y_true, predicted, zero_division=0), "f1": f1_score(y_true, predicted, zero_division=0),
        "accuracy": accuracy_score(y_true, predicted), "manual_precision": manual_precision,
        "manual_recall": manual_recall, "manual_f1": manual_f1,
    }
    for key in ("precision", "recall", "f1"):
        assert abs(values[key] - values[f"manual_{key}"]) <= 1e-12, f"{key} manual/library mismatch"
    return values


def _fmt(value: float) -> str:
    return f"{value:.6f}"


def main() -> None:
    np.random.seed(SEED)
    train = pd.read_csv(ROOT / "data" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv")
    y_train, y_test = train[TARGET], test[TARGET]
    x_train, x_test = train.drop(columns=[TARGET]), test.drop(columns=[TARGET])
    freq_counts = train["restaurant_id"].value_counts().to_dict()

    assert set(y_train.unique()) == {0, 1} and set(y_test.unique()) == {0, 1}
    leak_free_probe = build_features(x_train, freq_counts)
    assert not set(PROHIBITED) & set(leak_free_probe.columns)
    assert {"refund_issued", "delivery_time_min"}.issubset(_leaky_features(x_train, freq_counts).columns)

    train_counts, test_counts = y_train.value_counts().reindex([0, 1], fill_value=0), y_test.value_counts().reindex([0, 1], fill_value=0)
    dummy = DummyClassifier(strategy="most_frequent").fit(np.zeros((len(y_train), 1)), y_train)
    dummy_pred = dummy.predict(np.zeros((len(y_test), 1)))
    assert np.all(dummy_pred == 0), "majority class is not zero; explicit all-negative baseline required"
    dummy_accuracy = accuracy_score(y_test, dummy_pred)
    no_skill = float(y_train.mean())

    leaky = _pipeline(freq_counts, LogisticRegression(), leaky=True).fit(x_train, y_train)
    leaky_roc_auc = roc_auc_score(y_test, leaky.predict_proba(x_test)[:, 1])

    results = {}
    for name, model in [("default", LogisticRegression()), ("balanced", LogisticRegression(class_weight="balanced"))]:
        pipe = _pipeline(freq_counts, model).fit(x_train, y_train)
        pred = pipe.predict(x_test)
        results[name] = (_metrics(y_test, pred), pred, pipe.predict_proba(x_test)[:, 1])

    default_metrics, default_pred, default_prob = results["default"]
    balanced_metrics = results["balanced"][0]
    examples = pd.DataFrame({"order_id": test["order_id"].iloc[:5].to_numpy(), "actual": y_test.iloc[:5].to_numpy(), "predicted_at_0.5": default_pred[:5], "cancellation_probability": default_prob[:5]})

    def table(rows: list[list[object]], headers: list[str]) -> str:
        return "| " + " | ".join(headers) + " |\n| " + " | ".join(["---"] * len(headers)) + " |\n" + "\n".join("| " + " | ".join(map(str, row)) + " |" for row in rows)

    report = f'''# Part B — Cancellation Risk Modelling

## Business framing and evaluation strategy

The target is `cancelled`; positive class `1` means an order is cancelled and negative class `0` means it is completed. A false negative has business cost ₹120 and a false positive has business cost ₹15. The existing Part A stratified train/test split is used unchanged (seed 42).

Accuracy can be misleading when cancellations are rare because an all-negative model can appear strong while missing every cancellation. ROC-AUC is not the preferred headline metric because it can hide poor precision among rare positives; PR-AUC focuses on precision-recall performance for the positive class.

## Class distribution and no-skill baselines

{table([["Training", int(train_counts[0]), int(train_counts[1]), _fmt(y_train.mean())], ["Test", int(test_counts[0]), int(test_counts[1]), _fmt(y_test.mean())]], ["Split", "Not cancelled (0)", "Cancelled (1)", "Positive prevalence"])}

The `DummyClassifier(strategy="most_frequent")` predicts class 0 for every test order. Its test accuracy is **{_fmt(dummy_accuracy)}**. The no-skill PR-AUC baseline is the positive-class prevalence in the training set: **{_fmt(no_skill)}**.

## Leakage demonstration — not a valid production model

A plain logistic regression was fitted in an isolated demonstration pipeline that includes `refund_issued` and `delivery_time_min` alongside the shared engineered features. Its test ROC-AUC is **{_fmt(leaky_roc_auc)}**. This result is a leakage demonstration only and was not used for model comparison, tuning, selection, or deployment.

`refund_issued` is a post-cancellation/follow-up outcome, and `delivery_time_min` is only known after delivery; neither is available when the cancellation-risk prediction is made.

## Leak-free feature set and leakage register

The two Task 11 models use `build_features(train/test, freq_counts)` as the first pipeline transformer, with `freq_counts = train["restaurant_id"].value_counts().to_dict()`. The leak-free frame contains the approved order-time engineered fields only. It excludes `cancelled`, `refund_issued`, `delivery_time_min`, `order_id`, `customer_id`, `prep_time_min`, `rider_load`, and `is_value_outlier`; assertions in the script enforce this.

{table([["order_id", "Excluded", "Identifier."], ["customer_id", "Excluded", "Identifier."], ["cancelled", "Excluded", "Target."], ["refund_issued", "Excluded", "Post-cancellation/follow-up outcome."], ["delivery_time_min", "Excluded", "Known only after delivery."], ["prep_time_min", "Excluded", "Per-order availability at prediction time is not established."], ["rider_load", "Excluded", "Live workload availability at prediction time is not established."], ["is_value_outlier", "Excluded", "Audit-derived metadata, not an order-time input."], ["restaurant_id", "Included as frequency", "Training-derived frequency; raw identifier is not passed to the estimator."]], ["Feature", "Decision", "Reason"])}

## Logistic regression — default settings

{table([["Confusion matrix (rows actual, columns predicted)", "[0, 1]"], ["Matrix", str(default_metrics["matrix"])], ["Precision (class 1)", _fmt(default_metrics["precision"])], ["Recall (class 1)", _fmt(default_metrics["recall"])], ["F1 (class 1)", _fmt(default_metrics["f1"])], ["Accuracy (context)", _fmt(default_metrics["accuracy"])], ["Manual metric check", "All agree within 1e-12"]], ["Metric", "Value"])}

First five test orders in deterministic file order:

{table([[row[0], int(row[1]), int(row[2]), _fmt(row[3])] for row in examples.itertuples(index=False, name=None)], ["order_id", "actual cancelled", "predicted at 0.5", "cancellation probability"])}

## Logistic regression — class_weight="balanced"

{table([["Confusion matrix (rows actual, columns predicted)", "[0, 1]"], ["Matrix", str(balanced_metrics["matrix"])], ["Precision (class 1)", _fmt(balanced_metrics["precision"])], ["Recall (class 1)", _fmt(balanced_metrics["recall"])], ["F1 (class 1)", _fmt(balanced_metrics["f1"])], ["Accuracy (context)", _fmt(balanced_metrics["accuracy"])], ["Manual metric check", "All agree within 1e-12"]], ["Metric", "Value"])}

## Task 9–11 conclusions

The default and balanced models use the same split, shared leak-free features, training-derived preprocessing, and threshold 0.5. Class weighting generally shifts the trade-off toward identifying more positives, potentially reducing precision while improving recall; neither setting is universally superior without the later PR-AUC, cost, and threshold analyses. Tasks 12–16 are intentionally not implemented in this phase.
'''
    report_path = ROOT / "reports" / "partB_cancel_risk.md"
    report_path.write_text(report, encoding="utf-8")
    print(f"Training counts [0,1]: {int(train_counts[0])}, {int(train_counts[1])}")
    print(f"Test counts [0,1]: {int(test_counts[0])}, {int(test_counts[1])}")
    print(f"Dummy accuracy: {dummy_accuracy:.6f} | no-skill PR-AUC: {no_skill:.6f}")
    print(f"Leakage demonstration test ROC-AUC: {leaky_roc_auc:.6f}")
    for name, (metrics, _, _) in results.items():
        print(f"{name}: precision={metrics['precision']:.6f}, recall={metrics['recall']:.6f}, f1={metrics['f1']:.6f}")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
