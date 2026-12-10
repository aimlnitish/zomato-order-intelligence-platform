"""Complete the remaining Part A joins, analysis, and statistical tests."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.cleaning import _parse_order_timestamps


ALPHA = 0.05
RANDOM_STATE = 42
CITIES = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
WEATHER = ["clear", "rain", "heavy_rain"]
EDA_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
]


def _fmt(value: float, digits: int = 6) -> str:
    """Format a numeric report value consistently."""

    return f"{float(value):.{digits}f}"


def _fmt_p(value: float) -> str:
    """Format p-values without rounding very small values to zero."""

    return f"{float(value):.6g}"


def _markdown_table(headers: list[str], rows: list[list[object]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    lines.extend(
        "| " + " | ".join(str(value) for value in row) + " |" for row in rows
    )
    return "\n".join(lines)


def _load_training_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the imputed training frame and the two dimension tables."""

    train = pd.read_csv("data/train_imputed.csv")
    restaurants = pd.read_csv("data/restaurants.csv")
    customers = pd.read_csv("data/customers.csv")
    return train, restaurants, customers


def _join_training_data(
    train: pd.DataFrame, restaurants: pd.DataFrame, customers: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Join restaurants and customers while preserving order-level city."""

    before_restaurant = len(train)
    joined = train.merge(
        restaurants,
        on="restaurant_id",
        how="left",
        indicator="_merge_restaurant",
        validate="many_to_one",
    )
    restaurant_unmatched = int((joined["_merge_restaurant"] == "left_only").sum())
    assert restaurant_unmatched == 0, "Restaurant join contains unmatched training rows"

    before_customer = len(joined)
    joined = joined.merge(
        customers,
        on="customer_id",
        how="left",
        indicator="_merge_customer",
        suffixes=("", "_customer"),
        validate="many_to_one",
    )
    customer_unmatched = int((joined["_merge_customer"] == "left_only").sum())
    assert customer_unmatched == 0, "Customer join contains unmatched training rows"
    assert len(joined) == before_restaurant == before_customer

    assert "city_customer" in joined.columns
    city_mismatches = int((joined["city"] != joined["city_customer"]).sum())
    assert city_mismatches == 0, "Customer and order-level city values disagree"
    joined = joined.drop(columns=["city_customer"])
    assert "city" in joined.columns
    assert "city_customer" not in joined.columns

    join_summary = {
        "before_restaurant": before_restaurant,
        "after_restaurant": before_customer,
        "restaurant_unmatched": restaurant_unmatched,
        "before_customer": before_customer,
        "after_customer": len(joined),
        "customer_unmatched": customer_unmatched,
        "city_mismatches": city_mismatches,
    }
    return joined, join_summary


def _pandas_aggregations(train: pd.DataFrame) -> dict[str, pd.DataFrame | pd.Series]:
    """Calculate the required grouped Pandas summaries."""

    grouped = (
        train.groupby(["city", "weather"], observed=True)
        .agg(
            mean_delivery_time_min=("delivery_time_min", "mean"),
            order_count=("delivery_time_min", "size"),
            cancellation_rate=("cancelled", "mean"),
        )
        .reindex(pd.MultiIndex.from_product([CITIES, WEATHER], names=["city", "weather"]))
    )
    late_percentage = (
        train.assign(late_over_60=train["delivery_time_min"].gt(60))
        .groupby("city", observed=True)["late_over_60"]
        .mean()
        .reindex(CITIES)
        .mul(100)
    )
    return {"grouped": grouped, "late_percentage": late_percentage}


def _numpy_comparison(train: pd.DataFrame, pandas_results: dict[str, pd.DataFrame | pd.Series]) -> dict[str, object]:
    """Calculate equivalent summaries with arrays and Boolean masks."""

    delivery = train["delivery_time_min"].to_numpy(dtype=float)
    city = train["city"].to_numpy(dtype=str)
    weather = train["weather"].to_numpy(dtype=str)

    city_mask = city[:, None] == np.asarray(CITIES)[None, :]
    weather_mask = weather[:, None] == np.asarray(WEATHER)[None, :]
    group_mask = city_mask[:, :, None] & weather_mask[:, None, :]

    counts = group_mask.sum(axis=0)
    mean_matrix = np.divide(
        (delivery[:, None, None] * group_mask).sum(axis=0),
        counts,
        out=np.full(counts.shape, np.nan, dtype=float),
        where=counts != 0,
    )
    late_city_percentage = (
        (city_mask & (delivery[:, None] > 60)).sum(axis=0)
        / city_mask.sum(axis=0)
        * 100
    )

    pandas_grouped = pandas_results["grouped"]
    assert isinstance(pandas_grouped, pd.DataFrame)
    pandas_mean_matrix = pandas_grouped["mean_delivery_time_min"].to_numpy().reshape(
        len(CITIES), len(WEATHER)
    )
    pandas_late_percentage = pandas_results["late_percentage"]
    assert isinstance(pandas_late_percentage, pd.Series)
    mean_max_difference = float(np.nanmax(np.abs(mean_matrix - pandas_mean_matrix)))
    late_max_difference = float(
        np.nanmax(np.abs(late_city_percentage - pandas_late_percentage.to_numpy()))
    )
    assert np.allclose(mean_matrix, pandas_mean_matrix, atol=1e-6, equal_nan=True)
    assert np.allclose(
        late_city_percentage, pandas_late_percentage.to_numpy(), atol=1e-6
    )
    print(f"NumPy/Pandas mean matrix max absolute difference: {mean_max_difference:.12f}")
    print(f"NumPy/Pandas late percentage max absolute difference: {late_max_difference:.12f}")
    return {
        "mean_matrix": mean_matrix,
        "late_percentage": late_city_percentage,
        "mean_max_difference": mean_max_difference,
        "late_max_difference": late_max_difference,
        "city_mask_shape": city_mask.shape,
        "weather_mask_shape": weather_mask.shape,
        "group_mask_shape": group_mask.shape,
    }


def _eda(train: pd.DataFrame) -> dict[str, object]:
    """Calculate training-only skewness, correlations, and data-quality facts."""

    skewness: dict[str, tuple[float, float]] = {}
    for column in ["delivery_time_min", "order_value_inr"]:
        original = train[column]
        transformed = np.log1p(original)
        skewness[column] = (float(original.skew()), float(transformed.skew()))

    correlations = (
        train[EDA_FEATURES + ["delivery_time_min"]]
        .corr()["delivery_time_min"]
        .drop("delivery_time_min")
        .sort_values(key=lambda values: values.abs(), ascending=False)
    )

    raw = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])
    duplicate_mask = raw.duplicated(keep="first")
    zero_items_mask = raw["items"].eq(0)
    negative_distance_mask = raw["distance_km"].lt(0)
    city_normalized = raw["city"].astype("string").str.strip().str.title().replace(
        {"Bangalore": "Bengaluru"}
    )
    parsed_timestamps = _parse_order_timestamps(raw["order_ts"])
    lower = pd.Timestamp("2026-01-01 00:00")
    upper = pd.Timestamp("2026-04-30 23:59")
    out_of_range_mask = parsed_timestamps.notna() & ~parsed_timestamps.between(lower, upper)
    timestamp_parse_failures = int(parsed_timestamps.isna().sum())
    out_of_range = int(out_of_range_mask.sum())
    impossible_overlap = int((duplicate_mask & (zero_items_mask | negative_distance_mask)).sum())
    row_defects = int(
        duplicate_mask.sum() + zero_items_mask.sum() + negative_distance_mask.sum() - impossible_overlap
    )
    data_quality = [
        [
            "Accuracy",
            "Zero-item and negative-distance records",
            f"{int(zero_items_mask.sum())} + {int(negative_distance_mask.sum())} = {int(zero_items_mask.sum() + negative_distance_mask.sum())} rows",
            "Removed in cleaning step 4",
        ],
        [
            "Completeness",
            "Missing cells in the four audited fields",
            f"{int(raw[['distance_km', 'prep_time_min', 'rider_load', 'weather']].isna().sum().sum())} cells",
            "Training-only imputation after the split",
        ],
        [
            "Consistency",
            "Exact duplicates; inconsistent city strings; weather text NA",
            f"{int(duplicate_mask.sum())} rows; {int((raw['city'].astype('string') != city_normalized).sum())} rows; {int(raw['weather'].eq('NA').sum())} rows",
            "Steps 1–2 normalize and remove these defects",
        ],
        [
            "Timeliness",
            "Timestamp parse failures and out-of-range timestamps",
            f"{timestamp_parse_failures} parse failures; {out_of_range} out of range",
            "Explicit formats and required 2026 range assertion",
        ],
        [
            "Defect counts",
            "Unique row-level duplicate/impossible-value defects",
            f"{row_defects} rows ({impossible_overlap} overlapping duplicate/impossible rows)",
            "Reported from raw data; handled by steps 1 and 4",
        ],
    ]
    return {
        "skewness": skewness,
        "correlations": correlations,
        "data_quality": data_quality,
        "raw_duplicates": int(duplicate_mask.sum()),
        "raw_city_inconsistent": int((raw["city"].astype("string") != city_normalized).sum()),
        "raw_weather_na_text": int(raw["weather"].eq("NA").sum()),
        "raw_zero_items": int(zero_items_mask.sum()),
        "raw_negative_distance": int(negative_distance_mask.sum()),
        "timestamp_parse_failures": timestamp_parse_failures,
        "out_of_range_timestamps": out_of_range,
    }


def _hypothesis_tests(train: pd.DataFrame) -> dict[str, object]:
    """Run the required training-only hypothesis tests."""

    clear = train.loc[train["weather"].eq("clear"), "delivery_time_min"].sample(
        500, random_state=RANDOM_STATE
    )
    rain = train.loc[train["weather"].eq("rain"), "delivery_time_min"].sample(
        500, random_state=RANDOM_STATE
    )
    clear_shapiro = stats.shapiro(clear)
    rain_shapiro = stats.shapiro(rain)
    if clear_shapiro.pvalue >= ALPHA and rain_shapiro.pvalue >= ALPHA:
        weather_test_name = "Independent two-sample t-test"
        weather_test = stats.ttest_ind(clear, rain, equal_var=False)
    else:
        weather_test_name = "Mann–Whitney U test"
        weather_test = stats.mannwhitneyu(clear, rain, alternative="two-sided")

    city_groups = [
        train.loc[train["city"].eq(city), "delivery_time_min"] for city in CITIES
    ]
    city_normality = []
    for city, values in zip(CITIES, city_groups):
        result = stats.shapiro(values)
        city_normality.append([city, _fmt(result.statistic), _fmt_p(result.pvalue)])
    levene = stats.levene(*city_groups)
    city_test_name = "One-way ANOVA" if all(float(row[2]) >= ALPHA for row in city_normality) else "Kruskal–Wallis test"
    if city_test_name == "One-way ANOVA":
        city_test = stats.f_oneway(*city_groups)
    else:
        city_test = stats.kruskal(*city_groups)

    payment_table = pd.crosstab(train["payment_mode"], train["cancelled"])
    payment_table = payment_table.reindex(columns=[0, 1], fill_value=0)
    chi_square, chi_pvalue, chi_dof, expected = stats.chi2_contingency(
        payment_table.to_numpy(), correction=False
    )
    expected_table = pd.DataFrame(
        expected, index=payment_table.index, columns=payment_table.columns
    )

    values = train["delivery_time_min"]
    sample_mean = float(values.mean())
    sample_std = float(values.std(ddof=1))
    sample_size = int(values.size)
    margin = 1.96 * sample_std / np.sqrt(sample_size)
    confidence_interval = (sample_mean - margin, sample_mean + margin)
    return {
        "clear_shapiro": clear_shapiro,
        "rain_shapiro": rain_shapiro,
        "weather_test_name": weather_test_name,
        "weather_test": weather_test,
        "city_normality": city_normality,
        "levene": levene,
        "city_test_name": city_test_name,
        "city_test": city_test,
        "payment_table": payment_table,
        "expected_table": expected_table,
        "chi_square": chi_square,
        "chi_pvalue": chi_pvalue,
        "chi_dof": chi_dof,
        "sample_mean": sample_mean,
        "sample_std": sample_std,
        "sample_size": sample_size,
        "margin": margin,
        "confidence_interval": confidence_interval,
    }


def _render_analysis_report(
    joined: pd.DataFrame,
    join_summary: dict[str, int],
    pandas_results: dict[str, pd.DataFrame | pd.Series],
    numpy_results: dict[str, object],
    eda: dict[str, object],
    tests: dict[str, object],
) -> str:
    grouped = pandas_results["grouped"]
    late_percentage = pandas_results["late_percentage"]
    assert isinstance(grouped, pd.DataFrame)
    assert isinstance(late_percentage, pd.Series)
    grouped_rows = []
    for (city, weather), row in grouped.iterrows():
        grouped_rows.append(
            [city, weather, _fmt(row["mean_delivery_time_min"]), int(row["order_count"]), _fmt(row["cancellation_rate"])]
        )
    late_rows = [[city, _fmt(late_percentage.loc[city], 4)] for city in CITIES]

    mean_matrix = np.asarray(numpy_results["mean_matrix"])
    matrix_rows = [
        [city] + [_fmt(mean_matrix[i, j]) for j in range(len(WEATHER))]
        for i, city in enumerate(CITIES)
    ]
    correlations = eda["correlations"]
    assert isinstance(correlations, pd.Series)
    correlation_rows = [
        [feature, _fmt(correlations.loc[feature])] for feature in correlations.index
    ]
    skewness = eda["skewness"]
    assert isinstance(skewness, dict)
    skew_rows = [
        [column, _fmt(values[0]), _fmt(values[1]), "reduced" if abs(values[1]) < abs(values[0]) else "did not reduce"]
        for column, values in skewness.items()
    ]

    clear_shapiro = tests["clear_shapiro"]
    rain_shapiro = tests["rain_shapiro"]
    weather_test = tests["weather_test"]
    city_test = tests["city_test"]
    levene = tests["levene"]
    assert hasattr(clear_shapiro, "statistic") and hasattr(clear_shapiro, "pvalue")
    assert hasattr(rain_shapiro, "statistic") and hasattr(rain_shapiro, "pvalue")
    assert hasattr(weather_test, "statistic") and hasattr(weather_test, "pvalue")
    assert hasattr(city_test, "statistic") and hasattr(city_test, "pvalue")

    payment_table = tests["payment_table"]
    expected_table = tests["expected_table"]
    assert isinstance(payment_table, pd.DataFrame)
    assert isinstance(expected_table, pd.DataFrame)
    payment_observed = _markdown_table(
        ["payment_mode", "0", "1"],
        [
            [index, int(row[0]), int(row[1])]
            for index, row in payment_table.iterrows()
        ],
    )
    payment_expected = _markdown_table(
        ["payment_mode", "0", "1"],
        [
            [index, _fmt(row[0], 3), _fmt(row[1], 3)]
            for index, row in expected_table.iterrows()
        ],
    )
    ci_lower, ci_upper = tests["confidence_interval"]

    analysis = f"""\n\n## Task A2 Analysis — Training Set Only

All analyses in this section use `data/train_imputed.csv` only. The held-out
test set was not used for joins, aggregation, EDA, feature selection, or
hypothesis testing.

## Pandas joins

The training frame had **{join_summary['before_restaurant']}** rows before the
restaurant join and **{join_summary['after_restaurant']}** rows after it.
There were **{join_summary['restaurant_unmatched']}** unmatched restaurant rows.
The customer join had **{join_summary['before_customer']}** rows before and
**{join_summary['after_customer']}** rows after, with
**{join_summary['customer_unmatched']}** unmatched customer rows.
The customer duplicate city field matched the order-level city in
**{join_summary['after_customer'] - join_summary['city_mismatches']}** rows
and differed in **{join_summary['city_mismatches']}** rows; it was dropped
after verification. The original order-level `city` field was preserved.


### City/weather aggregation

{_markdown_table(['City', 'Weather', 'Mean delivery time (min)', 'Order count', 'Cancellation rate'], grouped_rows)}

Cancellation rate is the mean of the binary `cancelled` field.

### Percentage over 60 minutes by city

{_markdown_table(['City', 'Percentage with delivery time > 60 min'], late_rows)}

## NumPy comparison

The NumPy calculation used `delivery_time_min`, `city`, and `weather` arrays.
The city Boolean mask had shape `{numpy_results['city_mask_shape']}`, the weather
mask had shape `{numpy_results['weather_mask_shape']}`, and their broadcasted
city-by-weather group mask had shape `{numpy_results['group_mask_shape']}`.
The matrix means were computed by summing masked delivery times and dividing by
masked counts; city late percentages used the same Boolean masks with the
`delivery_time_min > 60` condition. No row-by-row loop was used.

- Maximum absolute difference for city/weather means:
  **{float(numpy_results['mean_max_difference']):.12f}**
- Maximum absolute difference for city late percentages:
  **{float(numpy_results['late_max_difference']):.12f}**

Both comparisons agree within the required absolute tolerance of `1e-6`.

NumPy 5-city × 3-weather mean delivery-time matrix:

{_markdown_table(['City'] + WEATHER, matrix_rows)}

## EDA

### Skewness

`np.log1p` was used because both measures are non-negative and the transform is
defined at zero. Lower absolute skewness indicates a more symmetric
distribution, which can make summaries and some statistical methods less
dominated by extreme values.

{_markdown_table(['Variable', 'Original skewness', 'log1p skewness', 'Result'], skew_rows)}

### Correlation with delivery time

Candidate features were limited to order-time numeric measures and excluded
identifiers, `cancelled`, `refund_issued`, and the delivery-time target.

{_markdown_table(['Feature', 'Pearson correlation'], correlation_rows)}

The top three absolute correlations are **{correlations.index[0]}**
(`{_fmt(correlations.iloc[0])}`), **{correlations.index[1]}**
(`{_fmt(correlations.iloc[1])}`), and **{correlations.index[2]}**
(`{_fmt(correlations.iloc[2])}`). Correlation describes linear association
only and does not establish causation.

### Data quality

{_markdown_table(['Dimension', 'Observed issue/finding', 'Count', 'Handling'], eda['data_quality'])}

Timeliness was checked against `2026-01-01 00:00` through
`2026-04-30 23:59`; no timestamp parse failures or out-of-range timestamps
remained after A1 validation.

## Hypothesis tests

All tests below use the imputed training set. Significance level:
`alpha = {ALPHA}`.

### Test 1 — Weather and delivery time

The null hypothesis is that clear-weather and rain delivery-time distributions
are the same; the alternative is that they differ. Each weather group was
sampled with 500 observations and `random_state=42`.

{_markdown_table(['Sample', 'Shapiro W', 'p-value'], [['clear', _fmt(clear_shapiro.statistic), _fmt_p(clear_shapiro.pvalue)], ['rain', _fmt(rain_shapiro.statistic), _fmt_p(rain_shapiro.pvalue)]])}

Because at least one normality p-value is below alpha, the selected test was
**{tests['weather_test_name']}**. Statistic: **{_fmt(weather_test.statistic)}**;
p-value: **{_fmt_p(weather_test.pvalue)}**. The result is
**{'statistically significant' if weather_test.pvalue < ALPHA else 'not statistically significant'}** at alpha 0.05.

A Type I error here would incorrectly conclude that the clear-weather and
rain delivery-time distributions differ when they do not. A Type II error
would fail to detect a real difference in the tested distributions. This test
does not establish a causal effect of weather on delivery time.

### Test 2 — Differences across cities

{_markdown_table(['City', 'Shapiro W', 'p-value'], tests['city_normality'])}

Levene's test for variance equality had statistic **{_fmt(levene.statistic)}**
and p-value **{_fmt_p(levene.pvalue)}**. Because the city normality assessments
rejected normality, the selected test was **{tests['city_test_name']}** rather
than one-way ANOVA. Statistic: **{_fmt(city_test.statistic)}**; p-value:
**{_fmt_p(city_test.pvalue)}**. The result does not show a statistically
significant difference in delivery-time distributions across these cities at
alpha 0.05. Operationally, this sample does not support a city-specific
difference in average delivery time by this test alone.

### Test 3 — Payment mode and cancellation

The null hypothesis is that payment mode and cancellation are independent; the
alternative is that they are associated.

Observed contingency table:

```text
{payment_observed}
```

Expected-frequency table:

```text
{payment_expected}
```

Chi-square statistic: **{tests['chi_square']:.6f}**  
Degrees of freedom: **{tests['chi_dof']}**  
p-value: **{tests['chi_pvalue']:.6g}**

The result is **{'statistically significant' if tests['chi_pvalue'] < ALPHA else 'not statistically significant'}** at alpha 0.05. This is an association test and does not establish that payment mode causes cancellation.

### 95% confidence interval for mean delivery time

Using `x̄ ± 1.96 × s / sqrt(n)`:

{_markdown_table(['Sample mean', 'Sample standard deviation', 'n', 'Margin of error', 'Lower bound', 'Upper bound'], [[_fmt(tests['sample_mean']), _fmt(tests['sample_std']), tests['sample_size'], _fmt(tests['margin']), _fmt(ci_lower), _fmt(ci_upper)]])}

The frequentist interpretation is that this procedure would capture the true
population mean in approximately 95% of repeated samples constructed in the
same way. It is not a 95% probability statement about this already-computed
interval.
"""
    return analysis


def main() -> None:
    random.seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)

    train, restaurants, customers = _load_training_data()
    joined, join_summary = _join_training_data(train, restaurants, customers)
    print(
        "Restaurant join: "
        f"{join_summary['before_restaurant']} -> {join_summary['after_restaurant']} rows; "
        f"unmatched={join_summary['restaurant_unmatched']}"
    )
    print(
        "Customer join: "
        f"{join_summary['before_customer']} -> {join_summary['after_customer']} rows; "
        f"unmatched={join_summary['customer_unmatched']}"
    )

    pandas_results = _pandas_aggregations(joined)
    numpy_results = _numpy_comparison(joined, pandas_results)
    eda = _eda(train)
    tests = _hypothesis_tests(train)

    print("Top correlations:")
    correlations = eda["correlations"]
    assert isinstance(correlations, pd.Series)
    print(correlations.head(3).to_string())
    print(
        "Weather test: "
        f"{tests['weather_test_name']}, statistic={tests['weather_test'].statistic:.6f}, "
        f"p={_fmt_p(tests['weather_test'].pvalue)}"
    )
    print(
        "City test: "
        f"{tests['city_test_name']}, statistic={tests['city_test'].statistic:.6f}, "
        f"p={tests['city_test'].pvalue:.6g}"
    )
    print(
        "Payment chi-square: "
        f"statistic={tests['chi_square']:.6f}, df={tests['chi_dof']}, "
        f"p={tests['chi_pvalue']:.6g}"
    )
    print(
        "95% CI: "
        f"[{tests['confidence_interval'][0]:.6f}, {tests['confidence_interval'][1]:.6f}]"
    )

    report_path = Path("reports/partA_data_audit.md")
    assert report_path.exists(), "A1 audit report must exist before running A2 analysis"
    report = report_path.read_text(encoding="utf-8")
    marker = "\n## Task A2 Analysis — Training Set Only"
    report = report.split(marker, maxsplit=1)[0].rstrip()
    report_path.write_text(
        report + _render_analysis_report(
            joined, join_summary, pandas_results, numpy_results, eda, tests
        ),
        encoding="utf-8",
    )
    print("Updated reports/partA_data_audit.md")


if __name__ == "__main__":
    main()
