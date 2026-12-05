"""Customer segmentation and PCA utilities for Part C."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

BEHAVIOR_FEATURES = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]


def validate_customers(customers: pd.DataFrame) -> None:
    missing = set(BEHAVIOR_FEATURES + ["customer_id"]) - set(customers.columns)
    if missing:
        raise ValueError(f"customers.csv is missing required columns: {sorted(missing)}")
    if customers["customer_id"].duplicated().any():
        raise ValueError("customer_id must be unique")
    if customers[BEHAVIOR_FEATURES].apply(pd.to_numeric, errors="coerce").isna().any().any():
        raise ValueError("customer behavioral features contain missing or non-numeric values")


def dunn_index(values: np.ndarray, labels: np.ndarray) -> float:
    """Return minimum inter-cluster distance divided by maximum intra distance."""

    distances = cdist(values, values, metric="euclidean")
    clusters = np.unique(labels)
    inter = [distances[np.ix_(labels == a, labels == b)].min() for i, a in enumerate(clusters) for b in clusters[i + 1:]]
    intra = []
    for cluster in clusters:
        points = values[labels == cluster]
        if len(points) > 1:
            intra.append(float(pdist(points, metric="euclidean").max()))
    denominator = max(intra, default=0.0)
    if denominator == 0:
        return float("inf") if inter and min(inter) > 0 else 0.0
    return float(min(inter) / denominator)


def evaluate_kmeans(values: np.ndarray, k_values=range(2, 8)) -> tuple[pd.DataFrame, dict[int, KMeans]]:
    results = []
    fitted = {}
    for k in k_values:
        model = KMeans(n_clusters=k, n_init=10, random_state=42).fit(values)
        fitted[k] = model
        results.append({"k": k, "wcss": float(model.inertia_), "dunn_index": dunn_index(values, model.labels_)})
    return pd.DataFrame(results), fitted


def choose_k(results: pd.DataFrame) -> tuple[int, str]:
    # Select the strongest Dunn value among the elbow candidates, using the
    # largest relative WCSS drop as the elbow evidence rather than hardcoding K.
    ordered = results.sort_values("k").reset_index(drop=True)
    drops = ordered["wcss"].diff(-1).iloc[:-1] / ordered["wcss"].iloc[:-1]
    elbow_k = int(ordered.iloc[int(drops.idxmax())]["k"])
    candidates = ordered[ordered["k"].between(max(2, elbow_k - 1), min(7, elbow_k + 1))]
    selected = int(candidates.sort_values(["dunn_index", "k"], ascending=[False, True]).iloc[0]["k"])
    explanation = f"The computed relative WCSS comparison identifies K={elbow_k} as the elbow; among nearby candidates, K={selected} has the strongest Dunn-index support."
    return selected, explanation


def fit_segmentation(customers: pd.DataFrame) -> dict[str, object]:
    validate_customers(customers)
    original = customers[BEHAVIOR_FEATURES].astype(float)
    scaler = StandardScaler().fit(original)
    standardized = scaler.transform(original)
    k_results, models = evaluate_kmeans(standardized)
    selected_k, selection_reason = choose_k(k_results)
    model = models[selected_k]
    pca = PCA().fit(standardized)
    centroids = pca.transform(model.cluster_centers_)
    assignments = customers[["customer_id"]].copy()
    assignments["segment"] = model.labels_
    profiles = customers[BEHAVIOR_FEATURES].astype(float).copy()
    profiles["segment"] = model.labels_
    profiles = profiles.groupby("segment").agg(customer_count=("segment", "size"), **{feature: (feature, "mean") for feature in BEHAVIOR_FEATURES}).reset_index()
    return {"features": original, "scaler": scaler, "standardized": standardized, "k_results": k_results, "models": models, "selected_k": selected_k, "selection_reason": selection_reason, "model": model, "pca": pca, "centroids_pca": centroids, "assignments": assignments, "profiles": profiles}
