"""Focused tests for Part E Task 5 drift monitoring (mlops/drift.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mlops.drift import (
    NUMERIC_FEATURES,
    ROOT,
    WEATHER_CATEGORIES,
    classify_psi,
    compute_numeric_drift,
    compute_weather_psi,
    make_shifted_test,
    run_comparison,
)


def test_numeric_psi_identical_and_empty_bin_smoothing():
    ref = pd.Series(np.linspace(1.0, 100.0, 100))
    same = compute_numeric_drift(ref, ref)
    assert same["bins"] == 10
    assert same["psi"] == pytest.approx(0.0, abs=1e-12)
    assert same["status"] == "No drift"

    # Shift all values into the top bin to exercise empty-bin 1e-4 smoothing without log(0)
    cur = pd.Series(np.full(100, 1000.0))
    shifted = compute_numeric_drift(ref, cur)
    assert np.isfinite(shifted["psi"])
    assert shifted["psi"] > 0.20
    assert shifted["status"] == "Significant drift"


def test_duplicate_quantile_edges_are_dropped():
    # Heavily discrete series produces fewer than 10 bins after dropping duplicate edges
    ref = pd.Series([0] * 80 + [1] * 10 + [2] * 10)
    cur = pd.Series([0] * 75 + [1] * 15 + [2] * 10)
    res = compute_numeric_drift(ref, cur)
    assert res["bins"] < 10
    assert res["bins"] >= 1
    assert np.isfinite(res["psi"])


def test_missing_weather_treated_as_own_category():
    ref = pd.Series(["clear", "rain", "heavy_rain", np.nan])
    cur = pd.Series(["clear", "rain", "heavy_rain", np.nan])
    res = compute_weather_psi(ref, cur)
    assert res["actual_shares"]["missing"] == pytest.approx(0.25)
    assert res["actual_shares"]["clear"] == pytest.approx(0.25)
    assert res["psi"] == pytest.approx(0.0, abs=1e-12)
    assert set(res["actual_shares"]) == set(WEATHER_CATEGORIES)


def test_unshifted_and_shifted_comparisons_on_real_data():
    train_df = pd.read_csv(ROOT / "data" / "train.csv")
    test_df = pd.read_csv(ROOT / "data" / "test.csv")

    unshifted = run_comparison(train_df, test_df)
    assert len(unshifted["numeric"]) == len(NUMERIC_FEATURES)
    for row in unshifted["numeric"]:
        assert row["psi"] <= 0.20, f"Unexpected unshifted drift on {row['feature']}: {row['psi']}"
    assert unshifted["weather"]["psi"] <= 0.20

    promo_row = next(r for r in unshifted["numeric"] if r["feature"] == "promo_used")
    assert promo_row["bins"] == 1
    assert promo_row["psi"] == pytest.approx(0.0, abs=1e-12)

    shifted_df = make_shifted_test(test_df, seed=42)
    shifted = run_comparison(train_df, shifted_df)
    dist_row = next(r for r in shifted["numeric"] if r["feature"] == "distance_km")
    assert dist_row["psi"] > 0.20
    assert dist_row["status"] == "Significant drift"
    assert shifted["weather"]["heavy_rain_share"] == pytest.approx(round(0.25 * len(test_df)) / len(test_df))
    assert shifted["weather"]["psi"] > 0.20
    assert classify_psi(shifted["weather"]["psi"]) == "Significant drift"


def test_shifted_weather_is_reproducible_with_seed_42():
    test_df = pd.read_csv(ROOT / "data" / "test.csv")
    s1 = make_shifted_test(test_df, seed=42)
    s2 = make_shifted_test(test_df, seed=42)
    assert s1["weather"].equals(s2["weather"])
    assert s1["distance_km"].equals(s2["distance_km"])
