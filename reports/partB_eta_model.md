# Part B — ETA Feature Engineering and Linear Models

## Business problem and evaluation

This report covers the complete B1 work for Tasks 1–4: business framing, feature engineering,
leakage assessment, linear regression, KNN regression, and regularisation analysis. The
business problem is to estimate delivery time for a customer-facing ETA. The target is
`delivery_time_min`, and the primary metric is RMSE in minutes. The training-mean baseline
predicts the training mean for every test order. Its test result is reported for context only,
not for model selection. The later Stage 1 success criterion is at least a 30% reduction in
test RMSE relative to this baseline; no final model decision is made in B1.

Training rows: **9568**. The Part A `data/train.csv` SHA-256 is
`00e17bb4d25310fac693d2bebc54a64cba72cacb88742595b17b18d3ea43919d`. The original Part A split is preserved.

Training mean: **53.916607 minutes**
Baseline test RMSE (reporting figure only): **14.749624 minutes**

## Feature engineering and leakage register

`build_features(df, freq_counts)` is the shared first pipeline step. It joins restaurant
attributes, derives hour, peak-hour, sine and cosine features, applies training-only restaurant
frequency encoding with unseen IDs mapped to zero, and creates distance-by-rain and distance-band
features. Timestamps are parsed using explicit supported formats, including the original
minute-level formats and the seconds-bearing format produced by Part A.

Restaurant frequency counts are computed once from the complete training set using
`train["restaurant_id"].value_counts().to_dict()`. This is acceptable because the encoding uses
no target information; unseen restaurant IDs receive a value of zero.



The per-order `prep_time_min` and `rider_load` fields are excluded because the synthetic
generator does not establish that either is available when the customer receives an ETA.
Restaurant-level `avg_prep_min` is a separate static restaurant attribute and is included; it
must not be confused with the excluded per-order preparation field. The same feature list and
feature-builder path are used in all B1 pipelines.

| Original field | Decision | Reason |
| --- | --- | --- |
| order_id | Excluded | Unique identifier; not a generalizable serving predictor. |
| customer_id | Excluded | Identifier; customer history is not represented as a stable feature here. |
| restaurant_id | Included as frequency | Raw identifier is not passed to the estimator; training-only frequency encoding is used. |
| order_ts | Included as derived features | Raw timestamp is excluded; hour, peak and cyclic time features are derived. |
| city | Included | Order-time location category. |
| items | Included | Known from the order. |
| order_value_inr | Included | Known basket value at order placement. |
| distance_km | Included | Known order-to-restaurant distance estimate. |
| prep_time_min | Excluded | Per-order availability at customer ETA time is not established by the generator. |
| rider_load | Excluded | Availability at customer ETA time is not established by the generator. |
| weather | Included | Order-time/contextual category in the supplied data. |
| payment_mode | Included | Known payment selection. |
| promo_used | Included | Known promotion choice. |
| delivery_time_min | Excluded | Prediction target. |
| cancelled | Excluded | Outcome information unavailable for ETA prediction. |
| refund_issued | Excluded | Post-outcome information and explicit leakage field. |
| is_value_outlier | Excluded | Part A audit metadata, not a serving feature. |

## Preprocessing

Numeric columns use training-fitted median imputation followed by standard scaling. Categorical
columns use training-fitted most-frequent imputation followed by
`OneHotEncoder(drop="first", handle_unknown="ignore")`. The dropped first category is the
baseline for dummy-variable coefficients. No test rows are used for fitting preprocessing,
frequency counts, model selection or regularisation strength.

## Linear regression

The linear regression pipeline's 5-fold shuffled CV RMSE was
**5.995034 ± 0.153917** minutes.

### Three largest coefficients by absolute magnitude

| Feature | Signed coefficient (minutes) | Interpretation |
| --- | --- | --- |
| cat__weather_heavy_rain | 14.004047 | Heavy rain is associated with approximately 14.00 more predicted minutes than clear weather, holding other features constant. |
| num__distance_km | 11.381947 | A one-standard-deviation increase in distance is associated with approximately 11.38 more predicted minutes, holding other features constant. |
| cat__weather_rain | 5.910087 | Rain is associated with approximately 5.91 more predicted minutes than clear weather, holding other features constant. |

For one-hot features, the coefficient is relative to the first category dropped by the encoder,
not an absolute category effect. The coefficient signs indicate direction after the complete
preprocessing transformation.

## KNN regression

Every odd `k` from 3 through 31 was evaluated with shuffled 5-fold CV using `random_state=42`.

| k | CV RMSE mean | CV RMSE std |
| --- | --- | --- |
| 3 | 8.460844 | 0.196330 |
| 5 | 8.012650 | 0.184238 |
| 7 | 7.814207 | 0.209448 |
| 9 | 7.739537 | 0.189082 |
| 11 | 7.680722 | 0.191822 |
| 13 | 7.651950 | 0.192590 |
| 15 | 7.642967 | 0.210891 |
| 17 | 7.663615 | 0.207044 |
| 19 | 7.682202 | 0.212372 |
| 21 | 7.704366 | 0.207549 |
| 23 | 7.711976 | 0.210270 |
| 25 | 7.723109 | 0.219529 |
| 27 | 7.748580 | 0.228429 |
| 29 | 7.763063 | 0.219590 |
| 31 | 7.781057 | 0.223994 |

Best KNN by CV only: **k=15**, CV RMSE **7.642967** minutes.

## Regularisation

Each model used the same 5-fold reproducible CV protocol and the following nine-value
logarithmic alpha grid: `0.0001, 0.001, 0.01, 0.1, 1, 10, 100, 1000, 10000`.

### Ridge

Selected alpha: `1`.

| Alpha | CV RMSE mean | CV RMSE std |
| --- | --- | --- |
| 0.0001 | 5.995034 | 0.153917 |
| 0.001 | 5.995033 | 0.153917 |
| 0.01 | 5.995033 | 0.153918 |
| 0.1 | 5.995030 | 0.153918 |
| 1 | 5.995008 | 0.153920 |
| 10 | 5.995857 | 0.153966 |
| 100 | 6.052255 | 0.155582 |
| 1000 | 6.525409 | 0.156180 |
| 10000 | 9.351103 | 0.217059 |
### Lasso

Selected alpha: `0.01`.

| Alpha | CV RMSE mean | CV RMSE std |
| --- | --- | --- |
| 0.0001 | 5.994941 | 0.153920 |
| 0.001 | 5.994289 | 0.153986 |
| 0.01 | 5.991551 | 0.153759 |
| 0.1 | 6.033272 | 0.156616 |
| 1 | 6.908252 | 0.153866 |
| 10 | 13.503126 | 0.313048 |
| 100 | 14.555099 | 0.291251 |
| 1000 | 14.555099 | 0.291251 |
| 10000 | 14.555099 | 0.291251 |

Lasso set **7** coefficients exactly to zero. The zero-coefficient features are:

`num__hour_sin`, `num__hour_cos`, `cat__city_Mumbai`, `cat__city_Pune`, `cat__payment_mode_cod`, `cat__payment_mode_wallet`, `cat__distance_band_medium`

A zeroed one-hot dummy coefficient means the model estimates no difference from its reference
category for that feature, conditional on the other model features.

Lasso's L1 penalty can produce exact zeros, while Ridge's L2 penalty generally shrinks coefficients without selecting exact zeros.
### ElasticNet

Selected alpha: `0.001`.

| Alpha | CV RMSE mean | CV RMSE std |
| --- | --- | --- |
| 0.0001 | 5.994976 | 0.153919 |
| 0.001 | 5.994733 | 0.153933 |
| 0.01 | 6.006507 | 0.154556 |
| 0.1 | 6.287413 | 0.157892 |
| 1 | 7.964747 | 0.183970 |
| 10 | 13.647943 | 0.276996 |
| 100 | 14.555099 | 0.291251 |
| 1000 | 14.555099 | 0.291251 |
| 10000 | 14.555099 | 0.291251 |

## Linear design-matrix rank check

After fitting the training preprocessing, the dense design matrix with an explicit intercept had
rank **31** and **31** columns. The equality check passed, confirming no rank
deficiency in the linear design.

## B1 scope and limitations

The B1 work covered Tasks 1–4: business framing, feature engineering,
leakage assessment, linear regression, KNN regression and regularisation.
At the end of B1, tree models, hyperparameter searches, residual analysis,
final model selection and the saved ETA pipeline remained pending.
Tasks 5–6 are now documented in the subsequent B2 sections.
The baseline test RMSE is a reporting figure only and was not used
for model selection.


## Validation split protocol

Tasks 5–6 use one ETA validation split created exactly as
`train_test_split(train, test_size=0.2, random_state=42)`. The split contains
**7654** model-training rows and **1914** held-out validation rows.
The same rows are reused for Random Forest validation, XGBoost early stopping and all
reported validation comparisons. The Part A test set is not used for tuning or model choice.

## Random Forest results

The Random Forest uses `n_estimators=300`, `max_depth=None`,
`min_samples_leaf=1`, `max_features=1.0`,
`random_state=42`, and `oob_score=True`. It was fit on the 80% split portion.

| Metric | Value |
| --- | --- |
| OOB R² | 0.807630 |
| Validation R² | 0.805378 |
| Validation RMSE (minutes) | 6.312098 |

### Top five impurity-based features

| Feature | Importance |
| --- | --- |
| num__distance_km | 0.633048 |
| num__avg_prep_min | 0.129415 |
| num__distance_rain_interaction | 0.055909 |
| num__is_peak_hour | 0.023418 |
| num__order_value_inr | 0.022817 |

### Top five permutation-importance features

| Feature | Mean decrease in validation score |
| --- | --- |
| num__distance_km | 9.660815 |
| num__avg_prep_min | 2.708667 |
| num__distance_rain_interaction | 1.320640 |
| num__is_peak_hour | 0.735243 |
| cat__weather_clear | 0.349550 |

Impurity importance measures total split-based impurity reduction and can favor continuous or
high-cardinality one-hot features. Permutation importance measures the validation-score change
when a feature is shuffled, so disagreement is expected when correlated features can substitute
for one another; rankings are therefore interpreted as complementary rather than causal effects.

## XGBoost results and early stopping

The direct XGBoost fit uses CPU histogram training, `n_estimators=500`, `max_depth=4`,
`learning_rate=0.05`, `min_child_weight=1`, `subsample=0.9`, `colsample_bytree=0.9`,
and early stopping after 30 rounds without validation-RMSE improvement. Early stopping is used
only for this direct fit, not in either search estimator.

| Metric | Value |
| --- | --- |
| Best iteration (0-based) | 140 |
| Validation RMSE (minutes) | 6.101829 |
| Validation R² | 0.818128 |

## GridSearchCV configuration and results

GridSearchCV searches the Random Forest family with 5-fold shuffled CV (`random_state=42`),
`scoring="neg_root_mean_squared_error"`, and no test data. Negative scores are converted to
positive RMSE for reporting. The best parameters were `{"max_depth": 12, "max_features": 1.0, "min_samples_leaf": 3, "n_estimators": 240}`;
the best CV RMSE was **6.361974** minutes and its validation RMSE on the
single held-out split was **6.240492** minutes.

## RandomizedSearchCV configuration and results

RandomizedSearchCV searches a different model family, XGBoost, with 20 sampled configurations,
5-fold shuffled CV (`random_state=42`), `scoring="neg_root_mean_squared_error"`, CPU histogram
training, and no early-stopping parameters. The best parameters were
`{"colsample_bytree": 0.8, "learning_rate": 0.08, "max_depth": 2, "min_child_weight": 1, "n_estimators": 320, "subsample": 0.9}`; the best CV RMSE was **6.085524**
minutes and its validation RMSE was **6.083631** minutes.

## Experiment log summary

`experiments/experiment_log.csv` contains **31** meaningful exploratory rows with the
required columns. Every row uses the SHA-256 of `data/train.csv` as `data_version`; all test
metric cells are blank, and no `FINAL` row is present. Validation RMSE values use the one
Task 5 split. Search selection uses CV RMSE from the training portion only.

## Comparison with B1 linear and regularized models

The existing B1 results remain unchanged. B1 linear regression reported 5-fold CV RMSE
**5.995034 ± 0.153917** minutes, while its KNN comparison selected `k=15` with CV RMSE
**7.642967** minutes. Ridge, Lasso and ElasticNet remain documented in the earlier B1 section;
the tree-model validation results above are held-out validation results from the shared 80/20
split and are not directly interchangeable with B1's cross-validation estimates. No test metric
was used to select any Task 5–6 model.

## B3 final model selection

The final candidate was selected using CV RMSE only from the existing B2 randomized-search
rows. The selected model is the CV-best XGBoost configuration, not the configuration with the
lowest validation RMSE. Its recorded CV RMSE was **6.085524** and its recorded
shared-split validation RMSE was **6.083631** minutes. The selected parameters were
`{"colsample_bytree": 0.8, "learning_rate": 0.08, "max_depth": 2, "min_child_weight": 1, "n_estimators": 320, "subsample": 0.9}`. The validation fit was independently reproduced at **6.083631**
minutes before refitting on all training rows. No test result was used for model selection.

## B3 test-set residual analysis

The complete final pipeline was refit on all 9,568 training rows, serialized, and verified before
the held-out test data was read. The test set was read once and one prediction array was reused for
all metrics and segment analyses. Residuals are defined as actual delivery time minus predicted
delivery time.

| Metric | Value |
| --- | ---: |
| Residual mean (minutes) | 0.046539 |
| Residual standard deviation (minutes) | 6.172114 |
| Test RMSE (minutes) | 6.170999 |
| Test MAE (minutes) | 4.712842 |
| Test R² | 0.824942 |

## RMSE by city

| City | Rows | RMSE (minutes) |
| --- | --- | --- |
| Bengaluru | 518 | 5.934454 |
| Delhi | 450 | 5.998661 |
| Hyderabad | 426 | 6.029246 |
| Mumbai | 525 | 6.089110 |
| Pune | 473 | 6.773800 |

## RMSE by distance band, including missing distance

The analysis bands are short (`distance_km <= 2`), medium (`2 < distance_km <= 5`),
and long (`distance_km > 5`). The long band combines the feature builder's existing `far` and
`very_far` categories; the model feature builder was not changed. Missing distances are retained
as a separate group.

| Distance group | Rows | RMSE (minutes) | Residual std (minutes) |
| --- | --- | --- | --- |
| short | 540 | 5.034775 | 5.021686 |
| medium | 1075 | 5.438114 | 5.440038 |
| long | 686 | 6.333103 | 6.336950 |
| distance missing | 91 | 14.101895 | 14.173640 |

The measured distance-group results above are used to state whether error spread widens with
distance. Overall test RMSE is 6.170999 minutes, while MAE is 4.712842 minutes. Errors increase across the observed distance bands, with the missing-distance segment showing substantially higher prediction error. Limitations include reliance on static restaurant metadata and the possibility that the
least reliable segment is represented by relatively few orders, especially the missing-distance
group.

## B3 final test metrics and 30% improvement criterion

The documented baseline test RMSE is **14.749624** minutes. The required threshold
is **10.324737** minutes (`baseline_test_RMSE * 0.70`). The final test RMSE is
**6.170999** minutes, so the 30% improvement criterion is **met**.

## Final artifact details

The complete pipeline is saved at `models/eta_pipeline.joblib` with `build_features` as its first
step, the preprocessing transformer, and the final estimator. It contains the full-training
restaurant frequency dictionary in the feature transformer's `kw_args`.

| Artifact property | Value |
| --- | --- |
| Path | `models/eta_pipeline.joblib` |
| Size (bytes) | 39794 |
| Size (MB, decimal) | 0.039794 |
| SHA-256 | `e6d1d06cb47e63fdbbaf3741be74dc54390040fb1a1a7c92825fcdbb4ce72634` |
| Under 25 MiB | **True** |

The project must be deployed with `data/restaurants.csv` and the importable `src.features` module.
Joblib/pickle artifacts must never be loaded from untrusted sources.

## Five-row reload verification

The saved artifact was loaded without refitting. Its first step was verified as
`feature_builder`, and it produced five finite predictions from the already-loaded test dataframe:

`51.332638, 50.018223, 59.282402, 41.801075, 48.703960`

## Experiment log and reproducibility

The canonical experiment log is `experiments/experiment_log.csv`. The existing 31 exploratory rows
were preserved with blank test metrics, and exactly one `FINAL` row was appended. The final row
retains the selected CV RMSE, the shared-split validation RMSE from before full-training refit,
and the one-time final test metrics. Reproduce B3 from the repository root with:

`PYTHONPATH=. python scripts/partB_eta_final_model.py`
