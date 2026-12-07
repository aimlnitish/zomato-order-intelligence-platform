# Model card — cancellation risk

## Intended use

Rank orders for supportive operational outreach. The risk score must not automatically cancel, deny service, or penalize a customer.

## Training data and method

The saved `models/cancel_pipeline.joblib` uses the shared `build_features` pipeline and training-derived restaurant frequencies, with fitted imputation/encoding/scaling and Logistic Regression. The application threshold is the separately selected **0.10** artifact threshold; the estimator's native `predict()` threshold is not the business threshold.

## Evaluation

Held-out test PR-AUC is **0.247160**, recall **0.528662**, precision **0.192575**, and estimated cost **₹5,894.65 per 1,000 orders** in the existing Part B report. The test positive rate is **6.5694%**. City-level measured fairness results are documented in `scripts/partE_responsible_ai.py` output and are descriptive only; cities are not claimed to be protected groups. No protected-attribute metrics, calibration metrics, or causal intervention results are available.

## Limitations and ethical considerations

Cancellation labels are synthetic and rare; small city positive counts make TPR/precision unstable. The score may encode operational or geographic disparities. Use the proposed human-oversight bands as safeguards, provide support and recourse, and audit outcomes before changing thresholds.
