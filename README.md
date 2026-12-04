# Zomato Order Intelligence Platform

An offline, CPU-first capstone implementation for delivery-time prediction and cancellation-risk modelling. The project uses the supplied synthetic Zomato-style order data and preserves one Part A train/test split for all Part B models.

## Current status

Completed:

- Part A data cleaning, validation, stratified split, outlier flagging, training-only imputation, joins, NumPy/Pandas checks, EDA, and hypothesis tests.
- Part B Stage 1 ETA Tasks 1–8, including feature engineering, model comparisons, tuning, residual analysis, and `models/eta_pipeline.joblib`.
- Part B Stage 2 cancellation Tasks 9–16, including leakage demonstration, logistic baselines, five-model CV comparison, tree analysis, OOF cost thresholding, SHAP explainability, and the final cancellation pipeline.
- Part B Stage 3 neural challenger Tasks 17–21, including the PyTorch MLP, validation threshold, checkpoint reload verification, and final test comparison.

Part C is the next major workstream. Parts D and E also remain pending. The API, support assistant, customer intelligence, anomaly detection, recommender, MLOps, fairness, and deployment components are not implemented yet.

## Business objectives and decisions

The completed Part B models support two offline decisions:

- Estimate delivery time in minutes using order-time fields and restaurant metadata.
- Estimate cancellation risk, where `cancelled=1` is the positive class. A missed cancellation costs ₹120 and a false alert costs ₹15.

The final cancellation candidate is default `LogisticRegression`, selected by mean five-fold PR-AUC. Its estimator uses the standard 0.5 prediction threshold. The separately saved `models/cancel_threshold.json` contains the OOF cost-selected application threshold of `0.10`; application code must apply that threshold when converting cancellation probabilities into business flags.

The final Stage 3 comparison kept Logistic Regression selected: Stage 2 achieved test PR-AUC `0.247160`, recall `0.528662`, and cost `₹5,894.65` per 1,000 orders, compared with the neural challenger at PR-AUC `0.242167`, recall `0.331210`, and cost `₹6,358.70`. The neural model had higher precision (`0.230088` versus `0.192575`), but its added complexity did not offset the lower PR-AUC, recall, and higher operating cost.

The neural challenger uses 30 preprocessed inputs, hidden layers of 64 and 32 units with BatchNorm before ReLU in each hidden layer, and one output logit. It has 4,289 parameters and is saved as a state dict at `models/cancel_mlp.pt`; it is an experimental comparison and does not replace the Stage 2 pipeline or `models/cancel_threshold.json`.

## Environment and reproduction

Run commands from the repository root with the project-local environment. The pinned stack is Python 3.12 with NumPy, pandas, SciPy, scikit-learn, imbalanced-learn, XGBoost, SHAP, joblib, PyTorch, FastAPI, Uvicorn, Pydantic, ChromaDB, and rank-bm25.

```bash
.venv/bin/python --version
.venv/bin/python -m py_compile scripts/partA_clean_and_audit.py scripts/partA_analysis.py
```

Completed workflow scripts:

```bash
.venv/bin/python scripts/partA_clean_and_audit.py
.venv/bin/python scripts/partA_analysis.py
.venv/bin/python scripts/partB_eta_features_and_linear_models.py
.venv/bin/python scripts/partB_eta_tree_models_and_tuning.py
.venv/bin/python scripts/partB_eta_final_model.py
.venv/bin/python scripts/partB_cancel_baselines.py
.venv/bin/python scripts/partB_cancel_model_comparison.py
.venv/bin/python scripts/partB_cancel_threshold_shap.py
.venv/bin/python scripts/partB_cancel_final_model.py
```

The scripts are deterministic where applicable and use seed 42 for modelling. The final cancellation script fits the full training split and saves the complete pipeline; threshold selection itself is performed only from training OOF probabilities.

## Repository structure

```text
data/                         supplied/generated source and Part A split files
src/                          reusable cleaning and feature engineering
scripts/                     runnable Part A and Part B workflows
reports/                     generated Part A, ETA, and cancellation evidence
models/                       ETA pipeline, cancellation pipeline, threshold JSON, neural checkpoint
experiments/                  ETA experiment log
docs/                         progress and architecture documentation
zomato_capstone_project_docs/ original requirements and planning documents
```

## Data and artifacts

- `data/train.csv`, `data/test.csv`: the shared Part A split with source missing values retained.
- `data/train_imputed.csv`, `data/test_imputed.csv`: Part A training-only imputed outputs.
- `reports/partA_data_audit.md`: Part A evidence.
- `reports/partB_eta_model.md`: ETA modelling evidence.
- `reports/partB_cancel_risk.md`: cancellation Tasks 9–16 evidence.
- `models/eta_pipeline.joblib`: fitted ETA pipeline.
- `models/cancel_pipeline.joblib`: fitted leak-free default-logistic cancellation pipeline, with `build_features` as its first step.
- `models/cancel_threshold.json`: application threshold and OOF selection evidence; this is not embedded into estimator `predict()`.
- `models/cancel_mlp.pt`: PyTorch neural challenger state dict; the Stage 2 logistic model remains selected for production.
- `reports/partB_neural_challenger.md`: Tasks 17–21 training history and comparison evidence.
- `reports/cancel_cv_fold_results.csv` and `reports/cancel_threshold_sweep.csv`: reproducible cancellation comparison and threshold results.

The saved models should only be loaded from trusted local artifacts. Model files are required to remain below 25 MB.

## Feature availability and limitations

Cancellation and ETA predictors exclude identifiers (`order_id`, `customer_id`), targets, post-outcome fields (`refund_issued`, `delivery_time_min`), and fields whose prediction-time availability is not established (`prep_time_min`, `rider_load`). The audit-derived `is_value_outlier` flag is also excluded. Restaurant frequency counts are learned from training data, and static restaurant metadata is joined by the shared feature builder.

The cancellation leakage demonstration intentionally includes `refund_issued` and `delivery_time_min` once for teaching purposes; it is not a production model. Test data is reserved for required reporting after feature, model, and threshold decisions are fixed. Synthetic data, static metadata, and offline evaluation limit how directly these results generalize to live operations.

## Pending work

Part C customer intelligence, Part D support assistant/RAG, Part E API/MLOps/responsible AI, final clean-clone reproduction, and submission Git audit remain pending. No API or support assistant is claimed to be complete.
