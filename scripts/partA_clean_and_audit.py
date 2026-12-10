"""Run the Part A Task A1 cleaning, split, outlier, and imputation workflow."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.cleaning import (
    MISSING_AUDIT_COLUMNS,
    clean_orders,
    flag_outliers,
    impute_train_test,
    validate_clean_orders,
)


def _missing_cells(df: pd.DataFrame) -> int:
    return int(df[MISSING_AUDIT_COLUMNS].isna().sum().sum())


def _report_table(rows: list[dict[str, object]]) -> str:
    lines = [
        "| Stage | Rows | Missing cells |",
        "|---|---:|---:|",
    ]
    lines.extend(
        f"| {row['stage']} | {row['rows']} | {row['missing_cells']} |"
        for row in rows
    )
    return "\n".join(lines)


def main() -> None:
    random.seed(42)
    np.random.seed(42)

    data_dir = Path("data")
    reports_dir = Path("reports")
    data_dir.mkdir(exist_ok=True)
    reports_dir.mkdir(exist_ok=True)

    # Keep this exact raw-data loading contract from the assignment.
    orders = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])
    audit_rows: list[dict[str, object]] = [
        {
            "stage": "Raw data",
            "rows": int(len(orders)),
            "missing_cells": _missing_cells(orders),
        }
    ]
    cleaned = clean_orders(orders)
    audit_rows.extend(cleaned.attrs["cleaning_log"])
    validate_clean_orders(cleaned)
    print(f"Cleaned rows: {len(cleaned)}")

    train, test = train_test_split(
        cleaned,
        test_size=0.20,
        random_state=42,
        stratify=cleaned["cancelled"],
    )
    train = train.reset_index(drop=True)
    test = test.reset_index(drop=True)
    print(f"Train rows: {len(train)}")
    print(f"Test rows: {len(test)}")

    train, test, fences = flag_outliers(train, test)
    train_outlier_count = int(train["is_value_outlier"].sum())
    test_outlier_count = int(test["is_value_outlier"].sum())
    print(f"Training outliers: {train_outlier_count}")
    print(f"Test outliers: {test_outlier_count}")
    audit_rows.extend(
        [
            {
                "stage": "Training set after outlier flagging",
                "rows": int(len(train)),
                "missing_cells": _missing_cells(train),
            },
            {
                "stage": "Test set after outlier flagging",
                "rows": int(len(test)),
                "missing_cells": _missing_cells(test),
            },
        ]
    )
    train.to_csv(data_dir / "train.csv", index=False)
    test.to_csv(data_dir / "test.csv", index=False)

    train_imputed, test_imputed, imputation_metadata = impute_train_test(train, test)
    print(f"Training missing cells after imputation: {int(train_imputed.isna().sum().sum())}")
    print(f"Test missing cells after imputation: {int(test_imputed.isna().sum().sum())}")
    audit_rows.extend(
        [
            {
                "stage": "Training set after imputation",
                "rows": int(len(train_imputed)),
                "missing_cells": _missing_cells(train_imputed),
            },
            {
                "stage": "Test set after imputation",
                "rows": int(len(test_imputed)),
                "missing_cells": _missing_cells(test_imputed),
            },
        ]
    )
    train_imputed.to_csv(data_dir / "train_imputed.csv", index=False)
    test_imputed.to_csv(data_dir / "test_imputed.csv", index=False)

    reference = [
        (12400, 1245),
        (12000, 1200),
        (12000, 1440),
        (12000, 1440),
        (11960, 1437),
    ]
    observed = [(int(row["rows"]), int(row["missing_cells"])) for row in audit_rows[:5]]
    if observed == reference:
        discrepancy_note = "Observed cleaning counts match the supplied reference counts."
    else:
        discrepancy_note = (
            "Observed cleaning counts differ from the supplied reference counts. "
            f"Observed first five stages: {observed}; reference: {reference}."
        )

    report = f"""# Part A Data Audit — Task A1

## Scope

This report covers Task A1: cleaning, validation, train/test splitting,
training-only outlier flagging, and training-only imputation. The cleaning
counts below describe the raw dataset and its derived train/test files; the
analytical statistics and hypothesis tests in the Task A2 section use the
training set only.

## Cleaning and dataset counts

{_report_table(audit_rows)}

{discrepancy_note}

Missing-cell counts in the cleaning stages cover exactly:
`distance_km`, `prep_time_min`, `rider_load`, and `weather`.

## Validation

All post-cleaning assertions passed:

- No duplicate rows remain.
- The five city values are Bengaluru, Mumbai, Delhi, Hyderabad, and Pune.
- Every item count is at least 1.
- Every present distance is positive.
- Every timestamp parsed successfully and falls within the required 2026 range.
- `order_value_inr` is numeric.

Cleaned row count: **{len(cleaned)}**.

## Train/test split

The cleaned data was split with an 80/20 stratified split on `cancelled`, using
`random_state=42`, before outlier fences or imputation statistics were learned.

- Training rows: **{len(train)}**
- Test rows: **{len(test)}**

## Outlier flagging

Training-only IQR fences were calculated for `order_value_inr`:

- Q1: `{fences['q1']:.6f}`
- Q3: `{fences['q3']:.6f}`
- IQR: `{fences['iqr']:.6f}`
- Lower fence: `{fences['lower_fence']:.6f}`
- Upper fence: `{fences['upper_fence']:.6f}`

Flagged rows were retained and marked with `is_value_outlier`:

- Training outliers: **{train_outlier_count}**
- Test outliers: **{test_outlier_count}**

## Imputation

Numeric missing values were filled using medians learned from the training set
only. Missing `weather` values were filled using the training-set mode:
`{imputation_metadata['weather_mode']}`. The learned values were then applied
to both datasets.

- Training missing cells after imputation: **{int(train_imputed.isna().sum().sum())}**
- Test missing cells after imputation: **{int(test_imputed.isna().sum().sum())}**

All missing values were removed from the imputed files. The original
`data/train.csv` and `data/test.csv` retain their missing values.

All preprocessing statistics used in this task were learned from training data
only.

## Generated files

- `data/train.csv`
- `data/test.csv`
- `data/train_imputed.csv`
- `data/test_imputed.csv`
"""
    report_path = reports_dir / "partA_data_audit.md"
    existing = report_path.read_text(encoding="utf-8") if report_path.exists() else ""
    marker = "\n## Task A2 Analysis — Training Set Only"
    suffix = existing[existing.index(marker):] if marker in existing else ""
    report_path.write_text(report.rstrip() + suffix + "\n", encoding="utf-8")
    print("Wrote reports/partA_data_audit.md")


if __name__ == "__main__":
    main()
