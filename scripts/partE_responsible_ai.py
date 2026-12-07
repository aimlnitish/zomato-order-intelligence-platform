"""Reproducible Responsible AI analysis for Part E Task 6."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
THRESHOLD = float(json.loads((ROOT / "models/cancel_threshold.json").read_text())["threshold"])
COST_FN = 120
COST_FP = 15

INVENTORY = {
    "restaurants.csv": {
        "restaurant_id": ("direct identifier", "Stable restaurant key."), "cuisine": ("non-identifying", "Restaurant category."), "rating": ("non-identifying", "Aggregate rating."), "avg_prep_min": ("non-identifying", "Aggregate preparation estimate."), "price_tier": ("non-identifying", "Coarse price category.")},
    "customers.csv": {
        "customer_id": ("direct identifier", "Customer key."), "city": ("quasi-identifier", "Geographic attribute."), "monthly_orders": ("non-identifying", "Behavioral aggregate."), "avg_order_value_inr": ("non-identifying", "Behavioral aggregate."), "promo_share": ("non-identifying", "Behavioral aggregate."), "late_night_share": ("non-identifying", "Behavioral aggregate.")},
    "orders.csv": {
        "order_id": ("direct identifier", "Order key."), "customer_id": ("direct identifier", "Linkable customer key."), "restaurant_id": ("direct identifier", "Linkable restaurant key."), "order_ts": ("quasi-identifier", "Temporal attribute."), "city": ("quasi-identifier", "Geographic attribute."), "items": ("non-identifying", "Order quantity."), "order_value_inr": ("non-identifying", "Transaction amount."), "distance_km": ("non-identifying", "Delivery distance."), "prep_time_min": ("non-identifying", "Operational measure."), "rider_load": ("non-identifying", "Operational measure."), "weather": ("non-identifying", "Context category."), "payment_mode": ("non-identifying", "Payment category."), "promo_used": ("non-identifying", "Promotion indicator."), "delivery_time_min": ("non-identifying", "Outcome measure."), "cancelled": ("non-identifying", "Outcome label."), "refund_issued": ("non-identifying", "Outcome label." )},
    "anomaly_truth.csv": {"order_id": ("direct identifier", "Links anomaly labels to an order.")},
    "interactions.csv": {"user_id": ("direct identifier", "Interaction-user key."), "restaurant_id": ("direct identifier", "Interaction-restaurant key."), "rating": ("non-identifying", "Rating value.")},
    "tickets.csv": {"ticket_id": ("direct identifier", "Support-ticket key."), "text": ("quasi-identifier", "Free text may contain identifying details."), "category": ("non-identifying", "Support category.")},
    "help_center.json": {"doc_id": ("direct identifier", "Document key."), "text": ("non-identifying", "Policy corpus text.")},
    "golden_set.json": {"question": ("quasi-identifier", "Free-text evaluation question."), "expected_doc_id": ("direct identifier", "Document key reference.")},
}


def _predictions() -> pd.DataFrame:
    data = pd.read_csv(ROOT / "data/test.csv")
    model = joblib.load(ROOT / "models/cancel_pipeline.joblib")
    data["probability"] = model.predict_proba(data)[:, list(model.classes_).index(1)]
    data["flag"] = data["probability"] >= THRESHOLD
    return data


def fairness_metrics(data: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict[str, float | None]]:
    d = _predictions() if data is None else data.copy()
    rows = []
    for city, g in d.groupby("city", sort=True):
        y = g["cancelled"].to_numpy(dtype=int); flag = g["flag"].to_numpy(dtype=bool)
        positives = int(y.sum()); negatives = int(len(y) - positives); selected = int(flag.sum())
        tp = int((flag & (y == 1)).sum()); fp = int((flag & (y == 0)).sum())
        rows.append({"city": city, "orders": len(g), "actual_cancellations": positives, "selection_rate": selected / len(g) if len(g) else None, "tpr": tp / positives if positives else None, "fpr": fp / negatives if negatives else None, "precision": tp / selected if selected else None})
    table = pd.DataFrame(rows)
    def spread(col):
        vals = table[col].dropna(); return float(vals.max() - vals.min()) if len(vals) else None
    rates = table["selection_rate"].dropna()
    summary = {"demographic_parity_difference": spread("selection_rate"), "equal_opportunity_difference": spread("tpr"), "selection_ratio": float(rates.min() / rates.max()) if len(rates) and rates.max() else None, "threshold": THRESHOLD}
    return table, summary


def oversight_bands(data: pd.DataFrame | None = None) -> pd.DataFrame:
    d = _predictions() if data is None else data.copy()
    bands = [("below_0.10", 0.0, 0.10, "No action"), ("0.10_to_below_0.20", 0.10, 0.20, "Proactive confirmation"), ("0.20_plus", 0.20, np.inf, "Human support call")]
    rows = []
    for name, low, high, action in bands:
        g = d[(d["probability"] >= low) & (d["probability"] < high)]
        actual = int(g["cancelled"].sum()); non = len(g) - actual
        # Below the production threshold the model predicts negative, so actual
        # cancellations are false negatives. In intervention bands, the model
        # predicts positive; only non-cancellations are false positives.
        false_negatives = actual if high <= THRESHOLD else 0
        false_positives = non if low >= THRESHOLD else 0
        rows.append({"band": name, "action": action, "orders": len(g), "expected_per_1000": len(g) / len(d) * 1000, "actual_cancellations": actual, "false_negatives": false_negatives, "false_positives": false_positives, "false_negative_cost_inr": false_negatives * COST_FN, "false_positive_cost_inr": false_positives * COST_FP, "classification_cost_inr": false_negatives * COST_FN + false_positives * COST_FP})
    return pd.DataFrame(rows)


def main() -> None:
    fair, summary = fairness_metrics(); print(fair.to_string(index=False)); print(json.dumps(summary, indent=2)); print(oversight_bands().to_string(index=False))


if __name__ == "__main__":
    main()
