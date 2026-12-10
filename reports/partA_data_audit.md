# Part A Data Audit — Data Preparation and Analysis

## Scope

This report documents the complete Part A implementation, covering Task A1 (data cleaning, validation, train/test splitting, outlier flagging and imputation) and Task A2 (Pandas joins, NumPy analysis, exploratory data analysis, data quality assessment and hypothesis testing).

A1 cleaning and validation statistics describe the raw dataset before the train/test split. Training-only outlier handling, imputation, and all A2 analyses use the training set; the held-out test set is reserved for final evaluation.

## Cleaning and dataset counts

| Stage | Rows | Missing cells |
|---|---:|---:|
| Raw data | 12400 | 1245 |
| After cleaning step 1 | 12000 | 1200 |
| After cleaning step 2 | 12000 | 1440 |
| After cleaning step 3 | 12000 | 1440 |
| After cleaning step 4 | 11960 | 1437 |
| Training set after outlier flagging | 9568 | 1148 |
| Test set after outlier flagging | 2392 | 289 |
| Training set after imputation | 9568 | 0 |
| Test set after imputation | 2392 | 0 |

Observed cleaning counts match the supplied reference counts.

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

Cleaned row count: **11960**.

## Train/test split

The cleaned data was split with an 80/20 stratified split on `cancelled`, using
`random_state=42`, before outlier fences or imputation statistics were learned.

- Training rows: **9568**
- Test rows: **2392**

## Outlier flagging

Training-only IQR fences were calculated for `order_value_inr`:

- Q1: `404.000000`
- Q3: `1066.000000`
- IQR: `662.000000`
- Lower fence: `-589.000000`
- Upper fence: `2059.000000`

Flagged rows were retained and marked with `is_value_outlier`:

- Training outliers: **124**
- Test outliers: **30**

## Imputation

Numeric missing values were filled using medians learned from the training set
only. Missing `weather` values were filled using the training-set mode:
`clear`. The learned values were then applied
to both datasets.

- Training missing cells after imputation: **0**
- Test missing cells after imputation: **0**

All missing values were removed from the imputed files. The original
`data/train.csv` and `data/test.csv` retain their missing values.

All preprocessing statistics used in this task were learned from training data
only.

## Generated files

- `data/train.csv`
- `data/test.csv`
- `data/train_imputed.csv`
- `data/test_imputed.csv`

## Task A2 Analysis — Training Set Only

All analyses in this section use `data/train_imputed.csv` only. The held-out
test set was not used for joins, aggregation, EDA, feature selection, or
hypothesis testing.

## Pandas joins

The training frame had **9568** rows before the
restaurant join and **9568** rows after it.
There were **0** unmatched restaurant rows.
The customer join had **9568** rows before and
**9568** rows after, with
**0** unmatched customer rows.
The customer duplicate city field matched the order-level city in
**9568** rows
and differed in **0** rows; it was dropped
after verification. The original order-level `city` field was preserved.


### City/weather aggregation

| City | Weather | Mean delivery time (min) | Order count | Cancellation rate |
|---|---|---|---|---|
| Bengaluru | clear | 51.683033 | 1332 | 0.059309 |
| Bengaluru | rain | 57.987857 | 420 | 0.052381 |
| Bengaluru | heavy_rain | 65.616429 | 140 | 0.164286 |
| Mumbai | clear | 51.495473 | 1502 | 0.073236 |
| Mumbai | rain | 58.149884 | 431 | 0.074246 |
| Mumbai | heavy_rain | 64.611290 | 186 | 0.134409 |
| Delhi | clear | 51.387730 | 1304 | 0.052147 |
| Delhi | rain | 57.213203 | 409 | 0.046455 |
| Delhi | heavy_rain | 64.714094 | 149 | 0.134228 |
| Hyderabad | clear | 51.418014 | 1249 | 0.056845 |
| Hyderabad | rain | 56.650411 | 365 | 0.063014 |
| Hyderabad | heavy_rain | 65.838655 | 119 | 0.117647 |
| Pune | clear | 51.621429 | 1372 | 0.051020 |
| Pune | rain | 57.215187 | 428 | 0.056075 |
| Pune | heavy_rain | 67.693827 | 162 | 0.160494 |

Cancellation rate is the mean of the binary `cancelled` field.

### Percentage over 60 minutes by city

| City | Percentage with delivery time > 60 min |
|---|---|
| Bengaluru | 30.2854 |
| Mumbai | 30.1085 |
| Delhi | 30.7197 |
| Hyderabad | 29.1979 |
| Pune | 30.0204 |

## NumPy comparison

The NumPy calculation used `delivery_time_min`, `city`, and `weather` arrays.
The city Boolean mask had shape `(9568, 5)`, the weather
mask had shape `(9568, 3)`, and their broadcasted
city-by-weather group mask had shape `(9568, 5, 3)`.
The matrix means were computed by summing masked delivery times and dividing by
masked counts; city late percentages used the same Boolean masks with the
`delivery_time_min > 60` condition. No row-by-row loop was used.

- Maximum absolute difference for city/weather means:
  **0.000000000000**
- Maximum absolute difference for city late percentages:
  **0.000000000000**

Both comparisons agree within the required absolute tolerance of `1e-6`.

NumPy 5-city × 3-weather mean delivery-time matrix:

| City | clear | rain | heavy_rain |
|---|---|---|---|
| Bengaluru | 51.683033 | 57.987857 | 65.616429 |
| Mumbai | 51.495473 | 58.149884 | 64.611290 |
| Delhi | 51.387730 | 57.213203 | 64.714094 |
| Hyderabad | 51.418014 | 56.650411 | 65.838655 |
| Pune | 51.621429 | 57.215187 | 67.693827 |

## EDA

### Skewness

`np.log1p` was used because both measures are non-negative and the transform is
defined at zero. Lower absolute skewness indicates a more symmetric
distribution, which can make summaries and some statistical methods less
dominated by extreme values.

| Variable | Original skewness | log1p skewness | Result |
|---|---|---|---|
| delivery_time_min | 0.717260 | -0.073006 | reduced |
| order_value_inr | 10.577801 | 0.674052 | reduced |

### Correlation with delivery time

Candidate features were limited to order-time numeric measures and excluded
identifiers, `cancelled`, `refund_issued`, and the delivery-time target.

| Feature | Pearson correlation |
|---|---|
| distance_km | 0.782005 |
| prep_time_min | 0.370282 |
| rider_load | 0.191450 |
| order_value_inr | 0.020950 |
| items | 0.014823 |
| promo_used | -0.009989 |

The top three absolute correlations are **distance_km**
(`0.782005`), **prep_time_min**
(`0.370282`), and **rider_load**
(`0.191450`). Correlation describes linear association
only and does not establish causation.

### Data quality

| Dimension | Concrete defect found | Count | Cleaning step / handling |
|---|---|---:|---|
| Accuracy | Records with impossible zero-item counts | 25 rows | Step 4 — removed |
| Accuracy | Records with negative distance | 15 rows | Step 4 — removed |
| Completeness | Missing cells across the four audited fields | 1,245 cells | Remaining missing values handled by training-only imputation after the split |
| Completeness | Weather encoded as text `NA` | 240 raw rows | Step 2 — converted to true missing values; subsequently imputed using the training-set mode |
| Consistency | Exact duplicate records | 400 rows | Step 1 — removed, keeping the first occurrence |
| Consistency | Inconsistent city strings (case, whitespace and spelling variants) | 1,481 rows | Step 2 — stripped whitespace, standardized title case and mapped Bangalore to Bengaluru |
| Consistency | Alternate day-first timestamp format | 2,400 rows | Step 3 — parsed using its explicit `%d/%m/%Y %H:%M` format |
| Consistency | Order values stored as text with currency prefix/commas | 1,200 rows | Step 3 — converted to numeric INR values |
| Timeliness | Timestamp parse failures or timestamps outside the required window | 0 rows | Step 3 — explicit-format parsing; validated against the required 2026 date range |

The missing-cell count is a cell count, not a distinct-row count. The 240 weather `NA` entries are part of the raw-data completeness issue and are converted to true missing values during cleaning step 2. Duplicate and impossible-value defects are handled before the training/test split.

Timeliness was checked against `2026-01-01 00:00` through `2026-04-30 23:59`; no timestamp parse failures or out-of-range timestamps remained after A1 validation.
## Hypothesis tests

All tests below use the imputed training set. Significance level:
`alpha = 0.05`.

### Test 1 — Weather and delivery time

The null hypothesis is that clear-weather and rain delivery-time distributions
are the same; the alternative is that they differ. Each weather group was
sampled with 500 observations and `random_state=42`.

| Sample | Shapiro W | p-value |
|---|---|---|
| clear | 0.965823 | 2.17467e-09 |
| rain | 0.982344 | 9.23174e-06 |

Because at least one normality p-value is below alpha, the selected test was
**Mann–Whitney U test**. Statistic: **89128.500000**;
p-value: **3.99596e-15**. The result is
**statistically significant** at alpha 0.05.

A Type I error here would incorrectly conclude that weather affects delivery
time when the tested distributions do not differ. A Type II error would fail to
detect a real difference in the tested distributions.

### Test 2 — Differences across cities

| City | Shapiro W | p-value |
|---|---|---|
| Bengaluru | 0.973603 | 3.52145e-18 |
| Mumbai | 0.972523 | 9.84449e-20 |
| Delhi | 0.973173 | 3.55084e-18 |
| Hyderabad | 0.966332 | 1.13333e-19 |
| Pune | 0.972697 | 7.11677e-19 |

Levene's test for variance equality had statistic **0.381775**
and p-value **0.821824**. Because the city normality assessments
rejected normality, the selected test was **Kruskal–Wallis test** rather
than one-way ANOVA. Statistic: **2.993592**; p-value:
**0.558898**. The result does not show a statistically
significant difference in delivery-time distributions across these cities at
alpha 0.05. Operationally, this sample does not support a city-specific
difference in average delivery time by this test alone.

### Test 3 — Payment mode and cancellation

The null hypothesis is that payment mode and cancellation are independent; the
alternative is that they are associated.

Observed contingency table:

```text
| payment_mode | 0 | 1 |
|---|---|---|
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |
```

Expected-frequency table:

```text
| payment_mode | 0 | 1 |
|---|---|---|
| card | 1810.269 | 126.731 |
| cod | 1701.858 | 119.142 |
| upi | 4577.541 | 320.459 |
| wallet | 852.331 | 59.669 |
```

Chi-square statistic: **182.224912**
Degrees of freedom: **3**
p-value: **2.91723e-39**

The result is **statistically significant** at alpha 0.05. This is an association test and does not establish that payment mode causes cancellation.

### 95% confidence interval for mean delivery time

Using `x̄ ± 1.96 × s / sqrt(n)`:

| Sample mean | Sample standard deviation | n | Margin of error | Lower bound | Upper bound |
|---|---|---|---|---|---|
| 53.916607 | 14.557477 | 9568 | 0.291697 | 53.624911 | 54.208304 |

The frequentist interpretation is that this procedure would capture the true
population mean in approximately 95% of repeated samples constructed in the
same way. It is not a 95% probability statement about this already-computed
interval.
