"""Order anomaly detection utilities for Part C."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, precision_score, recall_score

ANOMALY_FEATURES = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]


def prepare_orders(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    combined = pd.concat([train, test], ignore_index=True)
    if combined["order_id"].duplicated().any():
        raise ValueError("Combined orders contain duplicate order_id values")
    missing = set(ANOMALY_FEATURES + ["order_id"]) - set(combined.columns)
    if missing:
        raise ValueError(f"orders are missing anomaly columns: {sorted(missing)}")
    values = SimpleImputer(strategy="median").fit_transform(combined[ANOMALY_FEATURES])
    combined[ANOMALY_FEATURES] = values
    return combined


def align_truth(orders: pd.DataFrame, truth: pd.DataFrame) -> np.ndarray:
    if list(truth.columns) != ["order_id"]:
        raise ValueError("anomaly_truth.csv must contain exactly order_id")
    if truth["order_id"].duplicated().any():
        raise ValueError("anomaly_truth.csv contains duplicate order IDs")
    order_ids = set(orders["order_id"])
    truth_ids = set(truth["order_id"])
    missing = truth_ids - order_ids
    if missing:
        raise ValueError(f"{len(missing)} anomaly truth IDs do not match combined orders")
    labels = orders["order_id"].isin(truth_ids).astype(int).to_numpy()
    if labels.sum() != len(truth):
        raise ValueError("Truth alignment did not preserve every anomaly label")
    return labels


def _metrics(labels: np.ndarray, flags: np.ndarray) -> dict[str, float | int]:
    return {"flagged_count": int(flags.sum()), "true_positives": int(((flags == 1) & (labels == 1)).sum()), "precision": float(precision_score(labels, flags, zero_division=0)), "recall": float(recall_score(labels, flags, zero_division=0)), "f1": float(f1_score(labels, flags, zero_division=0))}


def detect_anomalies(orders: pd.DataFrame, truth: pd.DataFrame) -> dict[str, object]:
    labels = align_truth(orders, truth)
    values = orders[ANOMALY_FEATURES].to_numpy(dtype=float)
    basket = orders["order_value_inr"].to_numpy(dtype=float)
    z = (basket - basket.mean()) / basket.std(ddof=0)
    q1, q3 = np.quantile(basket, [0.25, 0.75])
    iqr = q3 - q1
    methods = {
        "Z-score": np.abs(z) > 3,
        "IQR": (basket < q1 - 1.5 * iqr) | (basket > q3 + 1.5 * iqr),
    }
    forest = IsolationForest(contamination=0.01, random_state=42).fit(values)
    methods["Isolation Forest"] = forest.predict(values) == -1
    results = pd.DataFrame([{ "method": name, **_metrics(labels, flags.astype(int))} for name, flags in methods.items()])
    sensitivity_rows = []
    for contamination in [0.005, 0.01, 0.02]:
        detector = IsolationForest(contamination=contamination, random_state=42).fit(values)
        sensitivity_rows.append({"contamination": contamination, **_metrics(labels, (detector.predict(values) == -1).astype(int))})
    return {"orders": orders, "labels": labels, "methods": methods, "results": results, "sensitivity": pd.DataFrame(sensitivity_rows), "z_score": z, "q1": q1, "q3": q3}
