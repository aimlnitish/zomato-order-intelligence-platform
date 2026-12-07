"""Part E Task 5: Data drift monitoring (KS and PSI) for numeric and weather inputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parents[1]

NUMERIC_FEATURES: tuple[str, ...] = (
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
)
# Monitored inputs excluded from the final model feature set due to leakage/availability concerns.
NON_MODEL_MONITORED_NOTES: dict[str, str] = {
    "prep_time_min": "monitored input; not a model feature (leakage)",
    "rider_load": "monitored input; not a model feature (availability)",
}
WEATHER_CATEGORIES: tuple[str, ...] = ("clear", "rain", "heavy_rain", "missing")
EPSILON: float = 1e-4
SEED: int = 42


def classify_psi(psi: float) -> str:
    """Classify PSI into No drift, Monitor, or Significant drift."""
    if psi < 0.10:
        return "No drift"
    if psi <= 0.20:
        return "Monitor"
    return "Significant drift"


def _psi_from_proportions(expected: np.ndarray, actual: np.ndarray, epsilon: float = EPSILON) -> float:
    exp_adj = np.where(expected == 0.0, epsilon, expected)
    act_adj = np.where(actual == 0.0, epsilon, actual)
    return float(np.sum((act_adj - exp_adj) * np.log(act_adj / exp_adj)))


def compute_numeric_drift(
    reference: pd.Series,
    current: pd.Series,
    n_quantiles: int = 10,
    epsilon: float = EPSILON,
) -> dict[str, Any]:
    """Compute two-sample KS test and reference-quantile PSI for a numeric feature."""
    ref = pd.to_numeric(reference, errors="coerce").dropna().to_numpy(dtype=float)
    cur = pd.to_numeric(current, errors="coerce").dropna().to_numpy(dtype=float)
    if len(ref) == 0 or len(cur) == 0:
        raise ValueError("Reference and current series must each contain at least one non-missing value.")

    ks_result = ks_2samp(ref, cur)
    raw_edges = np.quantile(ref, np.linspace(0.0, 1.0, n_quantiles + 1))
    unique_edges = np.unique(raw_edges)

    if len(unique_edges) <= 1:
        n_bins = 1
        exp_prop = np.array([1.0], dtype=float)
        act_prop = np.array([1.0], dtype=float)
    else:
        n_bins = len(unique_edges) - 1
        bin_edges = unique_edges.copy()
        bin_edges[0] = -np.inf
        bin_edges[-1] = np.inf
        exp_counts, _ = np.histogram(ref, bins=bin_edges)
        act_counts, _ = np.histogram(cur, bins=bin_edges)
        exp_prop = exp_counts / len(ref)
        act_prop = act_counts / len(cur)

    psi = _psi_from_proportions(exp_prop, act_prop, epsilon=epsilon)
    return {
        "ks_stat": float(ks_result.statistic),
        "ks_pvalue": float(ks_result.pvalue),
        "psi": psi,
        "bins": int(n_bins),
        "status": classify_psi(psi),
    }


def compute_weather_psi(
    reference: pd.Series,
    current: pd.Series,
    epsilon: float = EPSILON,
) -> dict[str, Any]:
    """Compute 4-category weather PSI treating missing values as 'missing'."""
    ref_norm = reference.fillna("missing").astype(str)
    cur_norm = current.fillna("missing").astype(str)

    ref_counts = ref_norm.value_counts()
    cur_counts = cur_norm.value_counts()
    n_ref = len(ref_norm)
    n_cur = len(cur_norm)

    exp_prop = np.array([ref_counts.get(cat, 0) / n_ref for cat in WEATHER_CATEGORIES], dtype=float)
    act_prop = np.array([cur_counts.get(cat, 0) / n_cur for cat in WEATHER_CATEGORIES], dtype=float)
    psi = _psi_from_proportions(exp_prop, act_prop, epsilon=epsilon)
    return {
        "psi": psi,
        "status": classify_psi(psi),
        "heavy_rain_share": float(cur_counts.get("heavy_rain", 0) / n_cur),
        "expected_shares": {cat: float(p) for cat, p in zip(WEATHER_CATEGORIES, exp_prop)},
        "actual_shares": {cat: float(p) for cat, p in zip(WEATHER_CATEGORIES, act_prop)},
    }


def make_shifted_test(test_df: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Create deliberately shifted test copy (+4 km distance, 25% heavy_rain weather)."""
    shifted = test_df.copy()
    shifted["distance_km"] = pd.to_numeric(shifted["distance_km"], errors="coerce") + 4.0

    target_heavy = int(round(0.25 * len(shifted)))
    weather_norm = shifted["weather"].fillna("missing").astype(str)
    is_heavy = weather_norm.eq("heavy_rain").to_numpy()
    current_heavy = int(is_heavy.sum())

    if current_heavy < target_heavy:
        needed = target_heavy - current_heavy
        non_heavy_indices = shifted.index[~is_heavy].to_numpy()
        rng = np.random.default_rng(seed)
        chosen = rng.choice(non_heavy_indices, size=needed, replace=False)
        shifted.loc[chosen, "weather"] = "heavy_rain"

    return shifted


def run_comparison(reference_df: pd.DataFrame, current_df: pd.DataFrame) -> dict[str, Any]:
    """Run numeric KS+PSI and weather PSI between reference and current DataFrames."""
    numeric_rows = []
    for col in NUMERIC_FEATURES:
        metrics = compute_numeric_drift(reference_df[col], current_df[col])
        numeric_rows.append({
            "feature": col,
            "note": NON_MODEL_MONITORED_NOTES.get(col, "model input"),
            **metrics,
        })
    weather_metrics = compute_weather_psi(reference_df["weather"], current_df["weather"])
    return {"numeric": numeric_rows, "weather": weather_metrics}


def _print_comparison(title: str, result: dict[str, Any]) -> None:
    print(f"\n=== {title} ===")
    print(
        f"{'Feature':<16} {'Role':<48} {'KS Stat':>9} {'KS p-val':>11} {'PSI':>10} {'Bins':>6} {'Status'}"
    )
    print("-" * 118)
    for row in result["numeric"]:
        print(
            f"{row['feature']:<16} {row['note']:<48} "
            f"{row['ks_stat']:>9.6f} {row['ks_pvalue']:>11.3e} "
            f"{row['psi']:>10.6f} {row['bins']:>6d} {row['status']}"
        )
    w = result["weather"]
    print(
        f"\nWeather (4 categories: {', '.join(WEATHER_CATEGORIES)}): "
        f"PSI={w['psi']:.6f}, Status={w['status']}, heavy_rain_share={w['heavy_rain_share']:.6f}"
    )


def main() -> None:
    train_df = pd.read_csv(ROOT / "data" / "train.csv")
    test_df = pd.read_csv(ROOT / "data" / "test.csv")
    shifted_df = make_shifted_test(test_df, seed=SEED)

    unshifted = run_comparison(train_df, test_df)
    shifted = run_comparison(train_df, shifted_df)

    _print_comparison("Comparison 1: data/train.csv vs data/test.csv (Unshifted)", unshifted)
    _print_comparison("Comparison 2: data/train.csv vs Shifted test.csv (+4 km, 25% heavy_rain)", shifted)


if __name__ == "__main__":
    main()
