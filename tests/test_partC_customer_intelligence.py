"""Focused unit tests for Part C using small synthetic fixtures."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.anomaly_detection import ANOMALY_FEATURES, align_truth, detect_anomalies, prepare_orders
from src.anomaly_detection import _metrics
from src.customer_segmentation import BEHAVIOR_FEATURES, choose_k, dunn_index, fit_segmentation, validate_customers
from src.recommender import ItemBasedRecommender, evaluate_recommender


def _customers(n: int = 18) -> pd.DataFrame:
    return pd.DataFrame({
        "customer_id": np.arange(1, n + 1),
        "monthly_orders": np.tile([2.0, 4.0, 10.0], n // 3),
        "avg_order_value_inr": np.tile([200.0, 450.0, 900.0], n // 3),
        "promo_share": np.tile([0.1, 0.4, 0.8], n // 3),
        "late_night_share": np.tile([0.05, 0.2, 0.6], n // 3),
    })


def _orders() -> pd.DataFrame:
    return pd.DataFrame({"order_id": [1, 2, 3], **{feature: [1.0, 2.0, 3.0] for feature in ANOMALY_FEATURES}})


def _ratings() -> pd.DataFrame:
    return pd.DataFrame({"user_id": [1, 1, 2, 2, 3], "restaurant_id": [1, 2, 1, 3, 2], "rating": [5.0, 1.0, 4.0, 2.0, 3.0]})


def test_customer_validation_rejects_missing_duplicate_and_invalid_values():
    customers = _customers()
    with pytest.raises(ValueError, match="missing"):
        validate_customers(customers.drop(columns=[BEHAVIOR_FEATURES[0]]))
    duplicate = pd.concat([customers, customers.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="unique"):
        validate_customers(duplicate)
    invalid = customers.copy()
    invalid["promo_share"] = invalid["promo_share"].astype(object)
    invalid.loc[0, "promo_share"] = "bad"
    with pytest.raises(ValueError, match="numeric"):
        validate_customers(invalid)


def test_kmeans_covers_k_2_through_7_and_profiles_are_original_scale():
    customers = _customers()
    result = fit_segmentation(customers)
    assert result["k_results"]["k"].tolist() == [2, 3, 4, 5, 6, 7]
    assert set(result["models"]) == set(range(2, 8))
    profile = result["profiles"]
    assigned = result["assignments"]
    expected = customers.assign(segment=assigned["segment"]).groupby("segment")[BEHAVIOR_FEATURES].mean().sort_index()
    pd.testing.assert_frame_equal(profile.set_index("segment")[BEHAVIOR_FEATURES].sort_index(), expected, check_index_type=False)
    assert profile["avg_order_value_inr"].max() > 100
    explained = result["pca"].explained_variance_ratio_
    assert explained.sum() == pytest.approx(1.0, abs=1e-12)
    cumulative = np.cumsum(explained)
    expected_components = int(np.argmax(cumulative >= 0.95) + 1)
    assert cumulative[expected_components - 1] >= 0.95
    if expected_components > 1:
        assert cumulative[expected_components - 2] < 0.95
    selected_k, reason = choose_k(result["k_results"])
    assert selected_k == result["selected_k"]
    assert reason == result["selection_reason"]
    assert "elbow" in reason and "Dunn" in reason


def test_dunn_index_matches_manual_calculation():
    values = np.array([[0.0], [1.0], [4.0], [5.0]])
    labels = np.array([0, 0, 1, 1])
    assert dunn_index(values, labels) == pytest.approx(3.0)


def test_prepare_orders_combines_and_median_imputes():
    train = _orders().iloc[:2].copy()
    test = _orders().iloc[2:].copy()
    train.loc[0, "rider_load"] = np.nan
    combined = prepare_orders(train, test)
    assert combined["order_id"].tolist() == [1, 2, 3]
    assert combined[ANOMALY_FEATURES].isna().sum().sum() == 0
    assert combined.loc[0, "rider_load"] == 2.5


def test_prepare_orders_rejects_duplicate_order_ids():
    orders = _orders()
    with pytest.raises(ValueError, match="duplicate"):
        prepare_orders(orders, orders.iloc[[0]])


def test_truth_alignment_matches_and_rejects_duplicate_or_unmatched_ids():
    orders = _orders()
    labels = align_truth(orders, pd.DataFrame({"order_id": [1]}))
    assert labels.tolist() == [1, 0, 0]
    with pytest.raises(ValueError, match="duplicate"):
        align_truth(orders, pd.DataFrame({"order_id": [1, 1]}))
    with pytest.raises(ValueError, match="match"):
        align_truth(orders, pd.DataFrame({"order_id": [99]}))


def test_anomaly_metrics_exact_and_zscore_iqr_flags():
    labels = np.array([0, 0, 1, 1, 1])
    flags = np.array([0, 1, 1, 0, 1])
    metrics = _metrics(labels, flags)
    assert metrics == {"flagged_count": 3, "true_positives": 2, "precision": pytest.approx(2 / 3), "recall": pytest.approx(2 / 3), "f1": pytest.approx(2 / 3)}

    normal_values = [100.0] * 20
    orders = pd.DataFrame({"order_id": range(1, 22), **{feature: normal_values + [1000.0] for feature in ANOMALY_FEATURES}})
    truth = pd.DataFrame({"order_id": [21]})
    result = detect_anomalies(orders, truth)
    basket = orders["order_value_inr"].to_numpy()
    expected_z = np.abs((basket - basket.mean()) / basket.std(ddof=0)) > 3
    q1, q3 = np.quantile(basket, [0.25, 0.75])
    expected_iqr = (basket < q1 - 1.5 * (q3 - q1)) | (basket > q3 + 1.5 * (q3 - q1))
    np.testing.assert_array_equal(result["methods"]["Z-score"], expected_z)
    np.testing.assert_array_equal(result["methods"]["IQR"], expected_iqr)
    z_metrics = result["results"].set_index("method").loc["Z-score"]
    assert int(z_metrics["flagged_count"]) == 1
    assert int(z_metrics["true_positives"]) == 1
    assert z_metrics["precision"] == pytest.approx(1.0)
    assert z_metrics["recall"] == pytest.approx(1.0)
    assert z_metrics["f1"] == pytest.approx(1.0)


def test_anomaly_sensitivity_levels():
    orders = _orders()
    truth = pd.DataFrame({"order_id": [3]})
    result = detect_anomalies(orders, truth)
    assert {"Z-score", "IQR", "Isolation Forest"} == set(result["results"]["method"])
    assert set(result["sensitivity"]["contamination"]) == {0.005, 0.01, 0.02}
    assert result["results"]["precision"].between(0, 1).all()
    assert result["results"]["recall"].between(0, 1).all()
    assert result["results"]["f1"].between(0, 1).all()


def test_recommender_uses_training_means_and_global_fallback():
    ratings = _ratings()
    model = ItemBasedRecommender(ratings.iloc[:4])
    assert model.user_means[1] == 3.0
    assert model.predict_one(99, 1) == pytest.approx(model.global_mean)
    model.similarity[:] = 0.0
    assert model.predict_one(1, 3) == pytest.approx(3.0)


def test_recommender_positive_neighbors_limit_and_tie_breaking():
    rows = [{"user_id": 1, "restaurant_id": item, "rating": float(item % 5 + 1)} for item in range(1, 13)]
    rows.append({"user_id": 2, "restaurant_id": 99, "rating": 5.0})
    model = ItemBasedRecommender(pd.DataFrame(rows))
    model.similarity[:] = 0.0
    target = model.item_index[99]
    model.similarity[target, model.item_index[1]] = 0.5
    model.similarity[target, model.item_index[2]] = 0.0
    model.similarity[target, model.item_index[3]] = -1.0
    for item in range(4, 13):
        model.similarity[target, model.item_index[item]] = 0.5
    prediction = model.predict_one(1, 99)
    user_mean = np.mean([item % 5 + 1 for item in range(1, 13)])
    selected = [1] + list(range(4, 13))
    assert len(selected) == 10
    expected = user_mean + sum(0.5 * ((item % 5 + 1) - user_mean) for item in selected) / 5.0
    assert prediction == pytest.approx(expected)
    assert 2 not in selected and 3 not in selected
    assert selected == sorted(selected)


def test_recommendations_exclude_rated_and_round_tie_breaking():
    ratings = _ratings()
    model = ItemBasedRecommender(ratings)
    model.items = [1, 2, 3, 4, 5]
    model.predict_one = lambda user_id, restaurant_id: {3: 3.1234564, 4: 3.1234561, 5: 3.2}.get(restaurant_id, 0.0)  # type: ignore[method-assign]
    recommendations = model.recommend(1, n=3)
    assert 1 not in recommendations["restaurant_id"].tolist()
    assert 2 not in recommendations["restaurant_id"].tolist()
    assert recommendations["restaurant_id"].tolist() == [5, 3, 4]
    assert round(3.1234564, 6) == round(3.1234561, 6)


def test_recommender_holdout_is_training_only():
    ratings = _ratings()
    result = evaluate_recommender(ratings)
    train = result["train"]
    test = result["test"]
    model = result["model"]
    expected_means = train.groupby("user_id")["rating"].mean().to_dict()
    assert model.user_means == expected_means
    assert model.global_mean == pytest.approx(train["rating"].mean())
    assert set(model.ratings.index).isdisjoint(set(test.index))
    expected_matrix = train.pivot(index="user_id", columns="restaurant_id", values="rating")
    pd.testing.assert_frame_equal(model.matrix, expected_matrix.reindex(index=model.users, columns=model.items))


def test_full_data_recommendation_reference_ids_and_exclusion():
    ratings = pd.read_csv("data/interactions.csv")
    model = ItemBasedRecommender(ratings)
    expected = {1: [71, 58, 56, 46, 6], 2: [42, 68, 10, 8, 59], 3: [1, 11, 12, 13, 14]}
    for user, expected_ids in expected.items():
        actual = model.recommend(user)["restaurant_id"].astype(int).tolist()
        assert actual == expected_ids
        rated = set(ratings.loc[ratings["user_id"] == user, "restaurant_id"])
        assert not rated.intersection(actual)
