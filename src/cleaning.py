"""Part A data cleaning, validation, splitting, and imputation helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


MISSING_AUDIT_COLUMNS = ["distance_km", "prep_time_min", "rider_load", "weather"]


def _missing_audit_cells(df: pd.DataFrame) -> int:
    """Return missing-cell count for the four required audit columns."""

    missing_columns = [column for column in MISSING_AUDIT_COLUMNS if column not in df]
    assert not missing_columns, f"Missing audit columns: {missing_columns}"
    return int(df[MISSING_AUDIT_COLUMNS].isna().sum().sum())


def _log_cleaning_stage(log: list[dict[str, Any]], stage: str, df: pd.DataFrame) -> None:
    """Record and print a cleaning-stage row count and audit missing-cell count."""

    entry = {
        "stage": stage,
        "rows": int(len(df)),
        "missing_cells": _missing_audit_cells(df),
    }
    log.append(entry)
    print(
        f"{stage}: rows={entry['rows']}, "
        f"missing_cells={entry['missing_cells']}"
    )


def _parse_order_timestamps(values: pd.Series) -> pd.Series:
    """Parse the two permitted timestamp formats with explicit formats."""

    text = values.astype("string")
    parsed = pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns]")

    iso_mask = text.str.match(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$", na=False)
    dmy_mask = text.str.match(r"^\d{2}/\d{2}/\d{4} \d{2}:\d{2}$", na=False)

    parsed.loc[iso_mask] = pd.to_datetime(
        text.loc[iso_mask], format="%Y-%m-%d %H:%M", errors="coerce"
    )
    parsed.loc[dmy_mask] = pd.to_datetime(
        text.loc[dmy_mask], format="%d/%m/%Y %H:%M", errors="coerce"
    )
    return parsed


def clean_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the four required cleaning steps in order.

    The cleaning-stage log is attached to the returned frame as
    ``cleaned.attrs["cleaning_log"]``. Missing-cell counts in that log cover
    only ``distance_km``, ``prep_time_min``, ``rider_load``, and ``weather``.
    """

    cleaned = df.copy()
    cleaning_log: list[dict[str, Any]] = []

    # Step 1: remove exact duplicate rows, keeping the first occurrence.
    cleaned = cleaned.drop_duplicates(keep="first").reset_index(drop=True)
    _log_cleaning_stage(cleaning_log, "After cleaning step 1", cleaned)

    # Step 2: standardise all string columns, then apply the required mappings.
    string_columns = cleaned.select_dtypes(include=["object", "string"]).columns
    for column in string_columns:
        cleaned[column] = cleaned[column].str.strip()
    cleaned["city"] = cleaned["city"].str.title().replace({"Bangalore": "Bengaluru"})
    cleaned["weather"] = cleaned["weather"].replace("NA", np.nan)
    _log_cleaning_stage(cleaning_log, "After cleaning step 2", cleaned)

    # Step 3: correct types using explicit parsing rules.
    order_value_text = (
        cleaned["order_value_inr"]
        .astype("string")
        .str.replace("INR", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    cleaned["order_value_inr"] = pd.to_numeric(order_value_text, errors="coerce")
    cleaned["items"] = pd.to_numeric(cleaned["items"], errors="coerce")
    cleaned["distance_km"] = pd.to_numeric(cleaned["distance_km"], errors="coerce")
    cleaned["prep_time_min"] = pd.to_numeric(cleaned["prep_time_min"], errors="coerce")
    cleaned["rider_load"] = pd.to_numeric(cleaned["rider_load"], errors="coerce")
    cleaned["order_ts"] = _parse_order_timestamps(cleaned["order_ts"])
    _log_cleaning_stage(cleaning_log, "After cleaning step 3", cleaned)

    # Step 4: remove impossible values, while retaining missing distances.
    cleaned = cleaned.loc[
        (cleaned["items"] != 0) & ~(cleaned["distance_km"] < 0)
    ].reset_index(drop=True)
    _log_cleaning_stage(cleaning_log, "After cleaning step 4", cleaned)

    cleaned.attrs["cleaning_log"] = cleaning_log
    return cleaned


def validate_clean_orders(df: pd.DataFrame) -> None:
    """Assert the required post-cleaning data contract."""

    assert not df.duplicated().any(), "Duplicate rows remain after cleaning"
    assert set(df["city"].dropna().unique()) == {
        "Bengaluru",
        "Mumbai",
        "Delhi",
        "Hyderabad",
        "Pune",
    }, "Unexpected city values after cleaning"
    assert (df["items"] >= 1).all(), "Items must be at least 1"
    assert df["distance_km"].dropna().gt(0).all(), "Present distances must be positive"
    assert df["order_ts"].notna().all(), "All timestamps must parse successfully"
    lower = pd.Timestamp("2026-01-01 00:00")
    upper = pd.Timestamp("2026-04-30 23:59")
    assert df["order_ts"].between(lower, upper).all(), "Timestamp outside permitted range"
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), (
        "order_value_inr must be numeric"
    )


def flag_outliers(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """Flag order-value outliers using IQR fences learned from training only."""

    train_flagged = train.copy()
    test_flagged = test.copy()
    q1 = float(train_flagged["order_value_inr"].quantile(0.25))
    q3 = float(train_flagged["order_value_inr"].quantile(0.75))
    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr

    def add_flag(frame: pd.DataFrame) -> pd.DataFrame:
        values = frame["order_value_inr"]
        frame["is_value_outlier"] = (
            values.lt(lower_fence) | values.gt(upper_fence)
        ).fillna(False).astype(int)
        return frame

    train_flagged = add_flag(train_flagged)
    test_flagged = add_flag(test_flagged)
    fences = {
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "lower_fence": lower_fence,
        "upper_fence": upper_fence,
    }
    return train_flagged, test_flagged, fences


def impute_train_test(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Impute numeric medians and weather mode learned from training only."""

    train_imputed = train.copy()
    test_imputed = test.copy()

    numeric_columns = train_imputed.select_dtypes(include=[np.number]).columns.tolist()
    numeric_medians = train_imputed[numeric_columns].median()
    train_imputed[numeric_columns] = train_imputed[numeric_columns].fillna(numeric_medians)
    test_imputed[numeric_columns] = test_imputed[numeric_columns].fillna(numeric_medians)

    weather_mode_values = train_imputed["weather"].dropna().mode()
    assert not weather_mode_values.empty, "Training weather has no non-missing mode"
    weather_mode = weather_mode_values.iloc[0]
    train_imputed["weather"] = train_imputed["weather"].fillna(weather_mode)
    test_imputed["weather"] = test_imputed["weather"].fillna(weather_mode)

    assert not train_imputed.isna().any().any(), "Training imputation left missing values"
    assert not test_imputed.isna().any().any(), "Test imputation left missing values"
    metadata = {
        "numeric_medians": {column: float(value) for column, value in numeric_medians.items()},
        "weather_mode": str(weather_mode),
    }
    return train_imputed, test_imputed, metadata
