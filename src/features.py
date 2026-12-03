"""Shared ETA feature engineering for offline training and serving."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
_RESTAURANTS_PATH = _REPOSITORY_ROOT / "data" / "restaurants.csv"


def _parse_order_timestamps(values: pd.Series) -> pd.Series:
    """Parse supported source and Part A serialized timestamp formats explicitly."""

    values = values.astype("string")
    parsed = pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns]")
    formats = (
        (r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}", "%Y-%m-%d %H:%M"),
        (r"\d{2}/\d{2}/\d{4} \d{2}:\d{2}", "%d/%m/%Y %H:%M"),
        # Part A writes parsed datetimes with seconds when serializing CSVs.
        (r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}", "%Y-%m-%d %H:%M:%S"),
        (r"\d{2}/\d{2}/\d{4} \d{2}:\d{2}:\d{2}", "%d/%m/%Y %H:%M:%S"),
    )
    for pattern, date_format in formats:
        mask = values.str.fullmatch(pattern, na=False)
        parsed.loc[mask] = pd.to_datetime(
            values.loc[mask], format=date_format, errors="coerce"
        )
    return parsed


def build_features(df: pd.DataFrame, freq_counts: dict[int, int]) -> pd.DataFrame:
    """Build order-time ETA predictors using supplied training frequencies.

    The per-order fields ``prep_time_min`` and ``rider_load`` are intentionally
    excluded because the generator does not establish their availability when a
    customer receives an ETA.  Restaurant ``avg_prep_min`` is static restaurant
    metadata and is a separate, permitted attribute.
    """

    orders = df.copy()
    restaurants = pd.read_csv(_RESTAURANTS_PATH)
    restaurant_columns = [
        "restaurant_id",
        "cuisine",
        "rating",
        "avg_prep_min",
        "price_tier",
    ]
    orders = orders.merge(
        restaurants[restaurant_columns],
        on="restaurant_id",
        how="left",
        validate="many_to_one",
    )

    timestamps = _parse_order_timestamps(orders["order_ts"])
    hour = timestamps.dt.hour.astype("float64")
    is_rain = orders["weather"].isin(["rain", "heavy_rain"]).astype(int)
    orders["order_hour"] = hour
    orders["is_peak_hour"] = hour.isin([19, 20, 21]).astype(int)
    orders["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    orders["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    orders["restaurant_frequency"] = (
        orders["restaurant_id"].map(freq_counts).fillna(0).astype(float)
    )
    orders["distance_rain_interaction"] = orders["distance_km"] * is_rain
    orders["distance_band"] = pd.cut(
        orders["distance_km"],
        bins=[-np.inf, 2, 5, 10, np.inf],
        labels=["near", "medium", "far", "very_far"],
    ).astype(object)

    feature_columns = [
        "city",
        "weather",
        "payment_mode",
        "cuisine",
        "items",
        "order_value_inr",
        "distance_km",
        "promo_used",
        "rating",
        "avg_prep_min",
        "price_tier",
        "order_hour",
        "is_peak_hour",
        "hour_sin",
        "hour_cos",
        "restaurant_frequency",
        "distance_rain_interaction",
        "distance_band",
    ]
    features = orders[feature_columns].copy()
    numeric_columns = [
        "items",
        "order_value_inr",
        "distance_km",
        "promo_used",
        "rating",
        "avg_prep_min",
        "price_tier",
        "order_hour",
        "is_peak_hour",
        "hour_sin",
        "hour_cos",
        "restaurant_frequency",
        "distance_rain_interaction",
    ]
    for column in numeric_columns:
        features[column] = pd.to_numeric(features[column], errors="coerce").astype(
            "float64"
        )
    for column in ["city", "weather", "payment_mode", "cuisine", "distance_band"]:
        # sklearn's imputers receive ordinary object columns and np.nan, not pd.NA.
        features[column] = features[column].astype(object).where(
            features[column].notna(), np.nan
        )
    return features
