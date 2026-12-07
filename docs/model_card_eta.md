# Model card — ETA pipeline

## Intended use

Estimate delivery time in minutes at order time for operational/customer ETA assistance. It is not a promise, dispatch decision, or penalty signal.

## Training data and method

The saved `models/eta_pipeline.joblib` was trained on the cleaned Part A training split using `src.features.build_features`, training-derived restaurant frequencies, median numeric imputation, most-frequent categorical imputation, scaling, one-hot encoding, and the selected ETA estimator. Raw order-time fields exclude post-outcome fields and per-order `prep_time_min`/`rider_load`.

## Evaluation

Measured on the held-out `data/test.csv`: RMSE **6.170999 minutes**, compared with the saved baseline RMSE **14.749624 minutes**. Existing Part B report segment results are RMSE by city; no fairness/protected-group metrics are available.

## Limitations and ethical considerations

Synthetic data, distribution shift, weather quality, unseen restaurants, and timestamp parsing can reduce accuracy. City is a predictive feature and may proxy unequal service conditions; city-level error monitoring should not be interpreted as protected-group fairness. ETA must be communicated as an estimate with human/customer recourse.
