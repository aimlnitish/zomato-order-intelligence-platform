import pandas as pd
from mlops import monitoring
from scripts.partE_responsible_ai import INVENTORY, THRESHOLD, fairness_metrics, oversight_bands


def test_fairness_zero_denominators_and_threshold():
    d = pd.DataFrame({"city": ["A", "A", "B"], "cancelled": [0, 0, 1], "probability": [0.2, 0.01, 0.2]})
    d["flag"] = d.probability >= THRESHOLD
    table, summary = fairness_metrics(d)
    row = table[table.city == "A"].iloc[0]
    assert row.tpr != row.tpr and row.precision == 0.0
    assert summary["threshold"] == 0.10


def test_oversight_boundaries():
    d = pd.DataFrame({"probability": [0.0999, 0.10, 0.1999, 0.20], "cancelled": [0, 1, 0, 1]})
    bands = oversight_bands(d)
    assert bands.orders.tolist() == [1, 2, 1]
    assert bands.action.tolist() == ["No action", "Proactive confirmation", "Human support call"]


def test_oversight_band_classification_costs_reconcile():
    d = pd.DataFrame({"probability": [0.05, 0.099, 0.10, 0.15, 0.20, 0.80], "cancelled": [1, 1, 0, 1, 0, 0]})
    bands = oversight_bands(d)
    assert bands.false_negatives.tolist() == [2, 0, 0]
    assert bands.false_positives.tolist() == [0, 1, 2]
    assert bands.classification_cost_inr.tolist() == [240, 15, 30]
    assert bands.classification_cost_inr.sum() == 285


def test_privacy_inventory_has_exact_eight_files_and_columns():
    assert set(INVENTORY) == {"restaurants.csv", "customers.csv", "orders.csv", "anomaly_truth.csv", "interactions.csv", "tickets.csv", "help_center.json", "golden_set.json"}
    assert set(INVENTORY["orders.csv"]) == set(pd.read_csv("data/orders.csv").columns)
