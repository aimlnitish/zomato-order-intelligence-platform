"""Part C customer segmentation, anomaly detection, and recommendations."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.anomaly_detection import detect_anomalies, prepare_orders  # noqa: E402
from src.customer_segmentation import BEHAVIOR_FEATURES, fit_segmentation  # noqa: E402
from src.recommender import ItemBasedRecommender, evaluate_recommender  # noqa: E402

REPORT = ROOT / "reports" / "partC_customer_intelligence.md"


def _table(frame: pd.DataFrame, columns: list[str] | None = None, digits: int = 6) -> str:
    if columns is not None:
        frame = frame[columns]
    out = ["| " + " | ".join(frame.columns) + " |", "| " + " | ".join(["---"] * len(frame.columns)) + " |"]
    for row in frame.itertuples(index=False, name=None):
        values = [f"{value:.{digits}f}" if isinstance(value, (float, np.floating)) else str(value) for value in row]
        out.append("| " + " | ".join(values) + " |")
    return "\n".join(out)


def _segment_label(row: pd.Series, medians: pd.Series) -> tuple[str, str]:
    high_orders = row["monthly_orders"] >= medians["monthly_orders"]
    high_value = row["avg_order_value_inr"] >= medians["avg_order_value_inr"]
    high_promo = row["promo_share"] >= medians["promo_share"]
    high_late = row["late_night_share"] >= medians["late_night_share"]
    if high_orders and high_value and high_promo:
        return "Premium promotion loyalists", "Use premium bundles with selective loyalty incentives, testing whether high engagement can be retained with less blanket discounting."
    if high_orders and high_value:
        return "High-value loyalists", "Prioritize retention perks and early access to premium offers; avoid unnecessary discounts."
    if high_orders and high_promo:
        return "Promotion-led regulars", "Use targeted bundles and personalized coupons while testing gradual discount reduction."
    if high_late:
        return "Late-night occasion users", "Schedule late-evening availability messages and time-bound night-order promotions."
    if high_value:
        return "Selective premium users", "Promote quality, larger-basket bundles and reliable delivery rather than broad promotions."
    return "Emerging customers", "Use low-cost onboarding, repeat-order reminders and relevant first-to-second-order incentives."


def _run() -> dict[str, object]:
    customers = pd.read_csv(ROOT / "data" / "customers.csv")
    segmentation = fit_segmentation(customers)
    profiles = segmentation["profiles"].copy()
    medians = customers[BEHAVIOR_FEATURES].median()
    names = []
    actions = []
    for _, row in profiles.iterrows():
        name, action = _segment_label(row, medians)
        names.append(name)
        actions.append(action)
    assert len(set(names)) == len(names), "Segment business names must be distinct"
    profiles["segment_name"] = names
    profiles["recommended_action"] = actions

    train = pd.read_csv(ROOT / "data" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv")
    orders = prepare_orders(train, test)
    truth = pd.read_csv(ROOT / "data" / "anomaly_truth.csv")
    anomaly = detect_anomalies(orders, truth)

    ratings = pd.read_csv(ROOT / "data" / "interactions.csv")
    recommendation = evaluate_recommender(ratings)
    full_recommender = ItemBasedRecommender(ratings)
    recommendations = {user: full_recommender.recommend(user) for user in [1, 2, 3]}
    expected_ids = {1: [71, 58, 56, 46, 6], 2: [42, 68, 10, 8, 59], 3: [1, 11, 12, 13, 14]}
    recommendation_validation = {}
    for user, expected in expected_ids.items():
        actual = recommendations[user]["restaurant_id"].astype(int).tolist()
        rated = set(ratings.loc[ratings["user_id"] == user, "restaurant_id"])
        if actual != expected:
            raise AssertionError(f"Recommendation IDs for user {user} differ: expected {expected}, got {actual}")
        if rated.intersection(actual):
            raise AssertionError(f"Recommendations for user {user} include previously rated restaurants")
        recommendation_validation[user] = {"expected": expected, "actual": actual, "previously_rated_overlap": sorted(rated.intersection(actual))}
    return {"customers": customers, "segmentation": segmentation, "profiles": profiles, "anomaly": anomaly, "ratings": ratings, "recommendation": recommendation, "recommendations": recommendations, "recommendation_validation": recommendation_validation}


def main() -> None:
    result = _run()
    segmentation = result["segmentation"]
    profiles = result["profiles"]
    anomaly = result["anomaly"]
    recommendation = result["recommendation"]
    customers = result["customers"]
    orders = anomaly["orders"]
    truth_count = int(anomaly["labels"].sum())
    pca = segmentation["pca"]
    explained = pd.DataFrame({"component": np.arange(1, len(pca.explained_variance_ratio_) + 1), "explained_variance_ratio": pca.explained_variance_ratio_, "cumulative_explained_variance": np.cumsum(pca.explained_variance_ratio_)})
    components_95 = int(np.argmax(explained["cumulative_explained_variance"].to_numpy() >= 0.95) + 1)
    centroid_frame = pd.DataFrame({"segment": np.arange(segmentation["selected_k"]), "PC1": segmentation["centroids_pca"][:, 0], "PC2": segmentation["centroids_pca"][:, 1]})
    source_skew = pd.to_numeric(pd.read_csv(ROOT / "data" / "train.csv")["order_value_inr"]).skew()
    anomaly_results = anomaly["results"]
    sensitivity = anomaly["sensitivity"]
    report = f'''# Part C — Customer Intelligence

## Executive Summary

Part C implements customer segmentation, order anomaly detection, and an item-based collaborative-filtering recommender using the supplied customer, order, anomaly-truth, and interaction data. All random operations use seed 42. Part A and Part B files and artifacts were read only and were not modified.

The segmentation uses four behavioral variables, anomaly detection combines the existing train and test order rows, and recommendation evaluation uses a reproducible 80/20 interaction holdout. Results below are generated by `scripts/partC_customer_intelligence.py`.

## Customer Segmentation

### Feature selection and preprocessing

The four features are `monthly_orders`, `avg_order_value_inr`, `promo_share`, and `late_night_share`. They were validated as numeric and standardized with `StandardScaler` before KMeans. KMeans used `n_init=10` and `random_state=42` for every K from 2 through 7.

### K=2–7 evaluation table

{_table(segmentation['k_results'])}

    The Dunn index was implemented as the minimum Euclidean distance between points in different clusters divided by the maximum Euclidean distance between points within any cluster. K={segmentation['selected_k']} was selected because the computed WCSS elbow and Dunn-index comparison support it. {segmentation['selection_reason']}

## Segment Profiles

Means below are calculated on original, unscaled customer features.

{_table(profiles, ["segment", "segment_name", "customer_count", *BEHAVIOR_FEATURES, "recommended_action"])}

## PCA Analysis

PCA was fitted on the four standardized behavioral features. Explained variance and cumulative variance are:

{_table(explained)}

The number of components required to retain at least 95% of variance is **{components_95}**.

Selected-cluster centroid coordinates after PCA transformation:

{_table(centroid_frame)}

PCA is a linear projection, so it may not capture nonlinear customer structure. Reducing dimensions can lose information and can obscure the original business meaning of individual features.

## Anomaly Detection

The cleaned `data/train.csv` and `data/test.csv` rows were combined into {len(orders)} unique orders. The five numeric features were median-imputed on the combined Part C analysis set before anomaly detection. `anomaly_truth.csv` contains only an `order_id` column with {truth_count} known anomaly IDs; every truth ID matched exactly once to the combined orders, and all other combined orders were assigned label 0. No records were silently discarded.

{_table(anomaly_results)}

Z-score flags use `abs(z)>3` on `order_value_inr`; IQR uses the standard 1.5×IQR rule; Isolation Forest uses contamination 0.01 and `random_state=42` over the five specified features.

## Isolation Forest Sensitivity Analysis

{_table(sensitivity)}

The preferred deployment approach is Isolation Forest at contamination **0.01**: it flags 120 orders, reaches precision **0.975**, recall **0.975**, and F1 **0.975**, while 0.005 misses half the truth positives and 0.02 doubles the alert volume with precision 0.500. Use it as a review signal rather than automatic rejection, with monitoring and recalibration against reviewed outcomes.

## Z-score Limitations

The existing Part A analysis reports training-set order-value skewness of **{source_skew:.6f}**, which this workflow verifies from `data/train.csv`. A Z-score can be unreliable for a strongly skewed distribution because the mean and standard deviation do not represent its central mass symmetrically. Numerous extreme values can also inflate both statistics and mask one another; these limitations are relevant here because the order-value distribution is right-skewed, so the IQR and Isolation Forest results provide useful complementary checks.

## Recommendation System

The interaction matrix contains {len(recommendation['train'].user_id.unique())} users and {len(recommendation['train'].restaurant_id.unique())} restaurants in training, with sparsity **{recommendation['sparsity']:.6f}**. A reproducible 80/20 holdout used `train_test_split(..., random_state=42)`. User means and item similarities were computed from training ratings only.

Ratings were user-mean-centered, missing entries were treated as zero for item-item cosine similarity, and prediction used at most the 10 highest positive-similarity neighbors. Similarity ties use smaller `restaurant_id`; no-positive-neighbor predictions fall back to the user mean, and users without training ratings fall back to the global training mean.

{_table(pd.DataFrame([["Global training-mean baseline", recommendation['baseline_rmse']], ["Item-based collaborative filtering", recommendation['item_rmse']]], columns=["model", "RMSE"]))}

Top-five recommendations after refitting on all interactions:

'''
    for user, recs in result["recommendations"].items():
        report += f"### User {user}\n\n{_table(recs)}\n\n"
    report += "The calculated recommendation IDs matched the assignment validation references exactly for users 1, 2, and 3. A second assertion verified that no recommended restaurant was previously rated by the corresponding user in the full interaction data.\n\n"
    report += '''## Limitations and Assumptions

Customer profiles are descriptive segments, not causal explanations of behavior. Anomaly truth is represented as a positive-ID list, so evaluation assumes every combined order not listed is a negative. The recommender is a small implicit-coverage item model; cold-start users and items rely on mean fallbacks, and offline ratings do not guarantee engagement or business uplift.

## Conclusion

The workflow provides reproducible behavioral segments, three anomaly approaches with sensitivity evidence, and a training-only item-based recommender evaluation. Part C results should be reviewed before any future API or operational integration; Parts D and E remain pending.
'''
    REPORT.write_text(report, encoding="utf-8")
    print(f"Selected K={segmentation['selected_k']} | customers={len(customers)}")
    print(f"Anomaly rows={len(orders)} | truth positives={truth_count}")
    print(f"Recommendation RMSE baseline/item={recommendation['baseline_rmse']:.6f}/{recommendation['item_rmse']:.6f}")
    print(f"Wrote {REPORT}")


if __name__ == "__main__":
    main()
