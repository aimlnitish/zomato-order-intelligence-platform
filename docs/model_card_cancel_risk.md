# Model card — cancellation risk

## Intended use

Rank orders for supportive operational outreach. The risk score must not automatically cancel, deny service, or penalize a customer.

## Training data and method

The saved `models/cancel_pipeline.joblib` uses the shared `build_features` pipeline and training-derived restaurant frequencies, with fitted imputation/encoding/scaling and Logistic Regression. The application threshold is the separately selected **0.10** artifact threshold; the estimator's native `predict()` threshold is not the business threshold.

## Evaluation

Held-out test PR-AUC is **0.247160**, recall **0.528662**, precision **0.192575**, and estimated cost **₹5,894.65 per 1,000 orders** in the existing Part B report. The test positive rate is **6.5694%**. City-level measured fairness results are documented in `scripts/partE_responsible_ai.py` output and are descriptive only; cities are not claimed to be protected groups. No protected-attribute metrics, calibration metrics, or causal intervention results are available.

### Held-out city diagnostics

At the saved application threshold of 0.10, city is treated as a geographic operational segment/proxy, not a protected demographic attribute.

| City | Orders | Actual cancellations | Selection rate | TPR | FPR | Precision |
|---|---:|---:|---:|---:|---:|---:|
| Bengaluru | 518 | 33 | 0.171815 | 0.363636 | 0.158763 | 0.134831 |
| Delhi | 450 | 25 | 0.153333 | 0.600000 | 0.127059 | 0.217391 |
| Hyderabad | 426 | 29 | 0.152582 | 0.551724 | 0.123426 | 0.246154 |
| Mumbai | 525 | 29 | 0.245714 | 0.724138 | 0.217742 | 0.162791 |
| Pune | 473 | 41 | 0.167019 | 0.463415 | 0.138889 | 0.240506 |

The positive counts are small, so city-level TPR and precision estimates are uncertain and should be monitored rather than treated as causal or protected-group conclusions.

## Limitations and ethical considerations

Cancellation labels are synthetic and rare; small city positive counts make TPR/precision unstable. The score may encode operational or geographic disparities. Use the proposed human-oversight bands as safeguards, provide support and recourse, and audit outcomes before changing thresholds.
