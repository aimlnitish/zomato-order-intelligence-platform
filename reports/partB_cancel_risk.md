# Part B — Cancellation Risk Modelling

## Business framing and evaluation strategy

The target is `cancelled`; positive class `1` means an order is cancelled and negative class `0` means it is completed. A false negative has business cost ₹120 and a false positive has business cost ₹15. The existing Part A stratified train/test split is used unchanged (seed 42).

Accuracy can be misleading when cancellations are rare because an all-negative model can appear strong while missing every cancellation. ROC-AUC is not the preferred headline metric because it can hide poor precision among rare positives; PR-AUC focuses on precision-recall performance for the positive class.

## Class distribution and no-skill baselines

| Split | Not cancelled (0) | Cancelled (1) | Positive prevalence |
| --- | --- | --- | --- |
| Training | 8942 | 626 | 0.065426 |
| Test | 2235 | 157 | 0.065635 |

The `DummyClassifier(strategy="most_frequent")` predicts class 0 for every test order. Its test accuracy is **0.934365**. The no-skill PR-AUC baseline is the positive-class prevalence in the training set: **0.065426**.

## Leakage demonstration — not a valid production model

A plain logistic regression was fitted in an isolated demonstration pipeline that includes `refund_issued` and `delivery_time_min` alongside the shared engineered features. Its test ROC-AUC is **0.997618**. This result is a leakage demonstration only and was not used for model comparison, tuning, selection, or deployment.

`refund_issued` is a post-cancellation/follow-up outcome, and `delivery_time_min` is only known after delivery; neither is available when the cancellation-risk prediction is made.

## Leak-free feature set and leakage register

The two Task 11 models use `build_features(train/test, freq_counts)` as the first pipeline transformer, with `freq_counts = train["restaurant_id"].value_counts().to_dict()`. The leak-free frame contains the approved order-time engineered fields only. It excludes `cancelled`, `refund_issued`, `delivery_time_min`, `order_id`, `customer_id`, `prep_time_min`, `rider_load`, and `is_value_outlier`; assertions in the script enforce this.

| Feature | Decision | Reason |
| --- | --- | --- |
| order_id | Excluded | Identifier. |
| customer_id | Excluded | Identifier. |
| cancelled | Excluded | Target. |
| refund_issued | Excluded | Post-cancellation/follow-up outcome. |
| delivery_time_min | Excluded | Known only after delivery. |
| prep_time_min | Excluded | Per-order availability at prediction time is not established. |
| rider_load | Excluded | Live workload availability at prediction time is not established. |
| is_value_outlier | Excluded | Audit-derived metadata, not an order-time input. |
| restaurant_id | Included as frequency | Training-derived frequency; raw identifier is not passed to the estimator. |

## Logistic regression — default settings

| Metric | Value |
| --- | --- |
| Confusion matrix (rows actual, columns predicted) | [0, 1] |
| Matrix | [[2231, 4], [150, 7]] |
| Precision (class 1) | 0.636364 |
| Recall (class 1) | 0.044586 |
| F1 (class 1) | 0.083333 |
| Accuracy (context) | 0.935619 |
| Manual metric check | All agree within 1e-12 |

First five test orders in deterministic file order:

| order_id | actual cancelled | predicted at 0.5 | cancellation probability |
| --- | --- | --- | --- |
| 100376 | 0 | 0 | 0.034125 |
| 105045 | 0 | 0 | 0.037897 |
| 105272 | 0 | 0 | 0.021327 |
| 104708 | 0 | 0 | 0.021195 |
| 101619 | 1 | 0 | 0.147504 |

## Logistic regression — class_weight="balanced"

| Metric | Value |
| --- | --- |
| Confusion matrix (rows actual, columns predicted) | [0, 1] |
| Matrix | [[1602, 633], [48, 109]] |
| Precision (class 1) | 0.146900 |
| Recall (class 1) | 0.694268 |
| F1 (class 1) | 0.242492 |
| Accuracy (context) | 0.715301 |
| Manual metric check | All agree within 1e-12 |

## Task 9–11 conclusions

The default and balanced models use the same split, shared leak-free features, training-derived preprocessing, and threshold 0.5. Class weighting generally shifts the trade-off toward identifying more positives, potentially reducing precision while improving recall; neither setting is universally superior without the later PR-AUC, cost, and threshold analyses. Tasks 12–16 were completed subsequently and are documented in the sections that follow.

## Cross-validation model comparison

Task 12 uses one shared `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` split list for all five approaches. Each fold fits the feature builder, imputers, encoders, scalers, and model using only that fold's training rows. PR-AUC and ROC-AUC use probabilities; precision, recall, and F1 use class-1 predictions at threshold 0.5. SMOTE uses `k_neighbors=5`, `random_state=42`, and runs inside an `imblearn.pipeline.Pipeline` during fold training only. XGBoost uses CPU histogram trees and fold-specific `scale_pos_weight`.

| model | mean_precision | mean_recall | mean_f1 | mean_pr_auc | pr_auc_std | mean_roc_auc |
| --- | --- | --- | --- | --- | --- | --- |
| Default Logistic Regression | 0.338095 | 0.017562 | 0.033336 | 0.206046 | 0.023115 | 0.741469 |
| Balanced Logistic Regression | 0.138664 | 0.653359 | 0.228677 | 0.199453 | 0.023210 | 0.738603 |
| SMOTE Logistic Regression | 0.134768 | 0.632597 | 0.222144 | 0.197606 | 0.018423 | 0.735764 |
| Balanced Random Forest | 0.268958 | 0.167835 | 0.206002 | 0.184389 | 0.018187 | 0.723898 |
| XGBoost | 0.162715 | 0.516025 | 0.247275 | 0.189098 | 0.023161 | 0.731343 |

Fold-level results were written to `reports/cancel_cv_fold_results.csv` (exactly five rows per approach).

## Model selection and near-tie assessment

The winner is **Default Logistic Regression**, selected strictly by the highest mean CV PR-AUC of **0.206046**. The runner-up is **Balanced Logistic Regression** with mean PR-AUC **0.199453**. The difference is **0.006593**. Using the top-ranked approach's fold PR-AUC standard deviation (**0.023115**) as the reference, this is **a near tie**. The test set was not used for this selection.

## Decision tree — unpruned

An unpruned `DecisionTreeClassifier(criterion="gini")` with unlimited depth was fitted on all training rows. Training PR-AUC is **1.000000** and test PR-AUC is **0.073946**. The test value is reported for Task 13 only and was not used for pruning.

## Decision tree — pruned

Pruning parameters were selected using only the shared five training folds, maximizing mean PR-AUC over `max_depth` in `[2, 3, 4, 5, 6, 8]` and `min_samples_leaf` in `[1, 5, 10]`. The selected parameters are `max_depth=4` and `min_samples_leaf=10`. Training PR-AUC is **0.201490** and test PR-AUC is **0.189534**.

The unpruned train-test PR-AUC gap is **0.926054**; the pruned gap is **0.011957**. Pruning **reduced** the observed generalization gap. This comparison is descriptive and does not claim universal improvement.

## Decision-tree root Gini calculation

For the training target, `p0=0.934574` and `p1=0.065426`. Therefore the manually calculated root impurity is `1 - (p0² + p1²) = 0.122291609574`. The fitted tree root impurity is **0.122291609574**; the absolute difference is `1.110e-16`, passing the `1e-9` assertion.

## Pruned decision-tree rules

Rules below are from the pruned tree, limited to displayed depth 4:

```text
|--- num__distance_km <= 1.52
|   |--- cat__payment_mode_cod <= 0.50
|   |   |--- num__order_value_inr <= 0.02
|   |   |   |--- num__distance_km <= 0.27
|   |   |   |   |--- class: 0
|   |   |   |--- num__distance_km >  0.27
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  0.02
|   |   |   |--- cat__weather_heavy_rain <= 0.50
|   |   |   |   |--- class: 0
|   |   |   |--- cat__weather_heavy_rain >  0.50
|   |   |   |   |--- class: 0
|   |--- cat__payment_mode_cod >  0.50
|   |   |--- num__order_value_inr <= 0.05
|   |   |   |--- num__avg_prep_min <= -2.23
|   |   |   |   |--- class: 0
|   |   |   |--- num__avg_prep_min >  -2.23
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  0.05
|   |   |   |--- num__order_value_inr <= 0.06
|   |   |   |   |--- class: 1
|   |   |   |--- num__order_value_inr >  0.06
|   |   |   |   |--- class: 0
|--- num__distance_km >  1.52
|   |--- cat__weather_heavy_rain <= 0.50
|   |   |--- num__order_value_inr <= -0.15
|   |   |   |--- num__hour_cos <= -1.37
|   |   |   |   |--- class: 0
|   |   |   |--- num__hour_cos >  -1.37
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  -0.15
|   |   |   |--- cat__payment_mode_cod <= 0.50
|   |   |   |   |--- class: 0
|   |   |   |--- cat__payment_mode_cod >  0.50
|   |   |   |   |--- class: 0
|   |--- cat__weather_heavy_rain >  0.50
|   |   |--- num__rating <= -0.90
|   |   |   |--- class: 0
|   |   |--- num__rating >  -0.90
|   |   |   |--- num__order_value_inr <= -0.19
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.19
|   |   |   |   |--- class: 1
```

## Task 12–13 conclusions

Task 12 compares the five required approaches under identical training-only folds and selects by mean PR-AUC. Task 13 reports the unpruned and training-selected pruned tree, including the root Gini verification and readable rules. Tasks 14–16 were completed subsequently and are documented in the sections that follow.

## Task 14 — OOF threshold optimization

The selected Task 12 model, default logistic regression, was refit in five training-only OOF folds using `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`. Each fold used restaurant frequencies and preprocessing fitted only on its fold's fitting rows. Every training row received exactly one finite OOF probability.

## OOF threshold sweep summary

Thresholds from 0.05 through 0.95 inclusive at 0.01 increments were evaluated. The full sweep is saved in `reports/cancel_threshold_sweep.csv`. The selected threshold is **0.10**, with minimum OOF cost **₹6170.57 per 1,000 orders**.

| Measure | OOF result |
| --- | --- |
| Selected threshold | 0.10 |
| TP / TN / FP / FN | 308 / 7550 / 1392 / 318 |
| Precision | 0.181176 |
| Recall | 0.492013 |
| F1 | 0.264832 |
| Threshold 0.50 cost/1,000 | ₹7746.13 |
| OOF cost reduction | ₹1575.56 (20.34%) |

Ties were resolved by higher recall and then higher threshold, as specified. Threshold selection used no test rows.

## Held-out test evaluation

After the threshold was fixed, a fresh default logistic regression was fitted on all training rows and evaluated on the held-out test set.

| Evaluation | Threshold | TN / FP / FN / TP | Precision | Recall | F1 | Cost/1,000 |
| --- | --- | --- | --- | --- | --- | --- |
| Selected OOF threshold | 0.1 | 1887 / 348 / 74 / 83 | 0.192575 | 0.528662 | 0.282313 | ₹5894.65 |
| 0.50 | 0.50 | 2231 / 4 / 150 / 7 | 0.636364 | 0.044586 | 0.083333 | ₹7550.17 |

The threshold artifact is `models/cancel_threshold.json`. It stores the selected threshold, cost assumptions, OOF metrics, seed, and fold count. No fitted cancellation pipeline was saved; that is Task 16.

## Task 15 — XGBoost SHAP explainability

XGBoost was fitted separately for explainability using the leak-free feature pipeline, full one-hot encoding, training-derived frequencies, CPU histogram trees, and training-class `scale_pos_weight`. It is not the Task 12 winner and does not replace the selected logistic model.

## Global SHAP feature importance

SHAP values were calculated on the test set with `shap.TreeExplainer`. Mean absolute SHAP magnitude is an explanatory association measure, not a causal effect.

| Rank | Feature | Mean absolute SHAP |
| --- | --- | --- |
| 1 | num__distance_km | 0.510724 |
| 2 | num__order_value_inr | 0.461521 |
| 3 | cat__payment_mode_cod | 0.404514 |
| 4 | num__promo_used | 0.261531 |
| 5 | num__avg_prep_min | 0.144826 |

## Individual high-, median-, and low-risk order explanations

The three orders were selected deterministically by highest, middle sorted position, and lowest XGBoost predicted cancellation probability. `order_id` is shown only for traceability and was not a model input.

**Highest-risk order** — order_id `106784`, actual cancellation `1`, XGBoost probability `0.943324`, SHAP base value `0.110451`. Largest signed contributions: `num__distance_km` +0.887697; `cat__payment_mode_cod` +0.664190; `num__order_value_inr` +0.218590. Positive contributions move the raw cancellation-risk margin upward; negative contributions move it downward. These are model explanations, not causal claims.

**Median-risk order** — order_id `107453`, actual cancellation `0`, XGBoost probability `0.264162`, SHAP base value `0.110451`. Largest signed contributions: `num__order_value_inr` -0.447412; `num__distance_km` -0.390654; `cat__payment_mode_cod` -0.275503. Positive contributions move the raw cancellation-risk margin upward; negative contributions move it downward. These are model explanations, not causal claims.

**Lowest-risk order** — order_id `100533`, actual cancellation `0`, XGBoost probability `0.008253`, SHAP base value `0.110451`. Largest signed contributions: `num__order_value_inr` -2.146273; `num__distance_km` -0.929709; `num__rating` -0.840134. Positive contributions move the raw cancellation-risk margin upward; negative contributions move it downward. These are model explanations, not causal claims.

## SHAP numerical verification

For the three selected orders, all feature SHAP contributions plus the base value were compared with the XGBoost raw output margin, not probability. All assertions passed with absolute errors: index 2138=5.215e-07, index 1315=3.129e-07, index 412=1.714e-06; the required tolerance was `1e-4`.

SHAP values decompose a model output relative to its expected base value. A positive value increases the raw cancellation-risk output and a negative value decreases it; these values describe associations learned by the XGBoost model, not causes. The explainer is intentionally separate from the selected logistic-regression production candidate.

## Tasks 14–16 conclusions

The threshold was selected from training OOF cost only, then evaluated once on held-out test data. XGBoost SHAP provides global and individual explanations with raw-margin additivity verification. Task 16 was subsequently completed as the final cancellation pipeline artifact documented in the next section.

## Task 16 — Final cancellation pipeline artifact

The selected model is **Default Logistic Regression**. The complete feature-engineering, preprocessing, and model pipeline was fitted on all 9568 training rows using the existing Part A split. The saved pipeline retains the training-derived restaurant frequency mapping.

Pipeline steps, in order:

| Order | Step | Configuration |
| --- | --- | --- |
| 1 | feature_builder | FunctionTransformer(build_features, validate=False) |
| 2 | preprocess | ColumnTransformer: median imputation + StandardScaler; most-frequent imputation + OneHotEncoder(drop=first, handle_unknown=ignore) |
| 3 | model | LogisticRegression() |

`build_features` is the first pipeline step. The artifact is [models/cancel_pipeline.joblib](../models/cancel_pipeline.joblib), with size **8314 bytes (0.007929 MB)** and SHA-256 **`a92c285e80f923f39e90fdc7c0a30f34e327a66bab23f49eb2973d89b1fb16b9`**. It is strictly below the 25 MB requirement.

Loaded-artifact validation on the first five test rows:

| order_id | actual cancelled | predicted label | probability |
| --- | --- | --- | --- |
| 100376 | 0 | 0 | 0.034125 |
| 105045 | 0 | 0 | 0.037897 |
| 105272 | 0 | 0 | 0.021327 |
| 104708 | 0 | 0 | 0.021195 |
| 101619 | 1 | 0 | 0.147504 |

All five loaded-artifact probabilities were finite and within [0, 1]. Loaded probabilities matched the original in-memory pipeline within absolute tolerance `1e-12` (`rtol=0`). Loaded `predict()` exactly matched `(predict_proba()[:, 1] >= 0.5)` for these rows. The threshold artifact remains `0.10` in `models/cancel_threshold.json` and was not modified. The estimator's normal `predict()` behavior uses threshold 0.5; the application layer must apply `models/cancel_threshold.json` for the cost-optimized business decision threshold of 0.10.
