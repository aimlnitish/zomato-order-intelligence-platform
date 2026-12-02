# Part A Data Audit — Task A1

## Scope

This report covers only Task A1: cleaning, validation, train/test splitting,
training-only outlier flagging, and training-only imputation. Pandas/NumPy
comparison, exploratory analysis, and hypothesis tests are not included yet.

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
