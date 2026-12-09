# Model card — ETA pipeline

## Intended use

Estimate delivery time in minutes at order time for operational/customer ETA assistance. It is not a promise, dispatch decision, or penalty signal.

## Training data and method

The saved `models/eta_pipeline.joblib` was trained on the cleaned Part A training split using `src.features.build_features`, training-derived restaurant frequencies, median numeric imputation, most-frequent categorical imputation, scaling, one-hot encoding, and the selected ETA estimator. Raw order-time fields exclude post-outcome fields and per-order `prep_time_min`/`rider_load`.

## Evaluation

Measured on the held-out `data/test.csv`: RMSE **6.170999 minutes**, compared with the saved baseline RMSE **14.749624 minutes**. Existing Part B report segment results are RMSE by city; no fairness/protected-group metrics are available.

### Held-out segment metrics

These values are reproduced from the existing Part B final ETA report using its single held-out prediction array and definitions.

| City | Orders | RMSE (minutes) |
|---|---:|---:|
| Bengaluru | 518 | 5.934454 |
| Delhi | 450 | 5.998661 |
| Hyderabad | 426 | 6.029246 |
| Mumbai | 525 | 6.089110 |
| Pune | 473 | 6.773800 |

| Distance group | Orders | RMSE (minutes) | Residual std (minutes) |
|---|---:|---:|---:|
| short | 540 | 5.034775 | 5.021686 |
| medium | 1075 | 5.438114 | 5.440038 |
| long | 686 | 6.333103 | 6.336950 |
| distance missing | 91 | 14.101895 | 14.173640 |

The distance groups are the report's `<=2`, `2–5`, `>5`, and missing-distance definitions. The missing-distance segment has the highest measured error and the smallest sample.

## Limitations and ethical considerations

Synthetic data, distribution shift, weather quality, unseen restaurants, and timestamp parsing can reduce accuracy. City is a predictive feature and may proxy unequal service conditions; city-level error monitoring should not be interpreted as protected-group fairness. ETA must be communicated as an estimate with human/customer recourse.
