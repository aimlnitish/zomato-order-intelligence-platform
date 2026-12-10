# Zomato Order Intelligence Platform

An offline, CPU-first capstone implementation for delivery-time prediction, cancellation-risk modelling, customer intelligence, and support-assistant retrieval. The project uses the supplied synthetic Zomato-style order data and preserves one Part A train/test split for all Part B models.

## Current status

Completed:

- Part A data cleaning, validation, stratified split, outlier flagging, training-only imputation, joins, NumPy/Pandas checks, EDA, and hypothesis tests.
- Part B Stage 1 ETA Tasks 1–8, including feature engineering, model comparisons, tuning, residual analysis, and `models/eta_pipeline.joblib`.
- Part B Stage 2 cancellation Tasks 9–16, including leakage demonstration, logistic baselines, five-model CV comparison, tree analysis, OOF cost thresholding, SHAP explainability, and the final cancellation pipeline.
- Part B Stage 3 neural challenger Tasks 17–21, including the PyTorch MLP, validation threshold, checkpoint reload verification, and final test comparison.
- Part C customer intelligence, including K=3 segmentation, anomaly detection, and item-based recommendations validated with 13 automated tests.
- Part D Tasks 1–6: ticket triage, persisted help-center embeddings, four retrieval strategies, grounded answers, dense-similarity threshold evaluation, input/output/harmful-content guardrails, and five-dimension judge evaluation.
- Part E Phase 1–2 and Task 6: FastAPI serving, release gates, JSONL prediction logging/monitoring, numeric/weather drift analysis, fairness analysis, privacy inventory, model cards, decision records, and proposed human-oversight bands.

Parts A–D and the implemented Part E API/MLOps/responsible-AI scope are complete. Historical Docker and local API evidence is retained in [docs/verification_log.md](docs/verification_log.md); no Docker rebuild is claimed by the current remediation. Live support-resource validation and final submission verification remain pending. Development dependencies are installed from `requirements.txt` into the project `.venv` when reproducing locally.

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

Part D uses the local `transformers`, `sentence-transformers`, ChromaDB, and `rank-bm25` packages. The local models used by the completed work are `Qwen/Qwen2.5-0.5B-Instruct`, `sentence-transformers/all-MiniLM-L6-v2`, and `cross-encoder/ms-marco-MiniLM-L-6-v2`.

Completed workflow scripts (run from the repository root; expected result is a successful script completion and its documented report/artifact output):

```bash
PYTHONPATH=. .venv/bin/python scripts/partA_clean_and_audit.py
PYTHONPATH=. .venv/bin/python scripts/partA_analysis.py
PYTHONPATH=. .venv/bin/python scripts/partB_eta_features_and_linear_models.py
PYTHONPATH=. .venv/bin/python scripts/partB_eta_tree_models_and_tuning.py
PYTHONPATH=. .venv/bin/python scripts/partB_eta_final_model.py
PYTHONPATH=. .venv/bin/python scripts/partB_cancel_baselines.py
PYTHONPATH=. .venv/bin/python scripts/partB_cancel_model_comparison.py
PYTHONPATH=. .venv/bin/python scripts/partB_cancel_threshold_shap.py
PYTHONPATH=. .venv/bin/python scripts/partB_cancel_final_model.py
PYTHONPATH=. .venv/bin/python scripts/partB_neural_challenger.py
PYTHONPATH=. .venv/bin/python scripts/partC_customer_intelligence.py
PYTHONPATH=. .venv/bin/python scripts/partD_triage_evaluation.py
PYTHONPATH=. .venv/bin/python scripts/partD_build_index.py
PYTHONPATH=. .venv/bin/python scripts/partD_retrieval_evaluation.py
PYTHONPATH=. .venv/bin/python -m app.support_answer
HF_HUB_OFFLINE=1 PYTHONPATH=. .venv/bin/python scripts/partD_judge_evaluation.py
```

Focused validation:

```bash
.venv/bin/python -m pytest tests/test_partC_customer_intelligence.py tests/test_partD_triage.py tests/test_partD_index.py tests/test_partD_retrieval.py tests/test_partD_answers.py tests/test_partD_guardrails.py tests/test_partD_judge.py -q
.venv/bin/python -m py_compile scripts/partD_triage_evaluation.py scripts/partD_build_index.py scripts/partD_retrieval_evaluation.py app/support_answer.py app/guardrails.py scripts/partD_judge_evaluation.py
```

The scripts are deterministic where applicable and use seed 42 for modelling. The final cancellation script fits the full training split and saves the complete pipeline; threshold selection itself is performed only from training OOF probabilities.

## Repository structure

```text
data/                         supplied/generated source, golden, and OOS files
src/                          reusable Part A and Part C modules
app/                          importable triage and grounded-answer services
prompts/                      version-controlled triage and RAG prompts
scripts/                      runnable Part A–D workflows
reports/                      generated Part A–D evidence
models/                       ETA pipeline, cancellation pipeline, threshold JSON, neural checkpoint
experiments/                  ETA experiment log
docs/                         progress and architecture documentation
zomato_capstone_project_docs/ original requirements and planning documents
```

## Data and artifacts

### `orders.csv` data dictionary

| Column | Description |
|---|---|
| `order_id` | Unique order identifier. |
| `customer_id` | Customer identifier associated with the order. |
| `restaurant_id` | Restaurant identifier associated with the order. |
| `order_ts` | Order timestamp. |
| `city` | Customer/order city. |
| `items` | Number of items in the order. |
| `order_value_inr` | Order value in Indian rupees. |
| `distance_km` | Delivery distance in kilometers. |
| `prep_time_min` | Restaurant preparation time in minutes. |
| `rider_load` | Rider workload indicator at order time. |
| `weather` | Weather category during the order. |
| `payment_mode` | Payment method used. |
| `promo_used` | Binary promotion-used indicator. |
| `delivery_time_min` | Delivery duration in minutes. |
| `cancelled` | Binary cancellation target. |
| `refund_issued` | Binary refund indicator. |

Supporting generated datasets: `restaurants.csv` contains restaurant metadata; `customers.csv` contains customer behavioral summaries; `interactions.csv` contains user–restaurant ratings; `anomaly_truth.csv` contains known anomalous order IDs; `tickets.csv` contains labeled support tickets; `help_center.json` contains support-policy documents; `golden_set.json` contains retrieval questions and expected documents; and `oos_questions.json` contains out-of-scope retrieval questions. The `train`/`test` CSVs and imputed variants are derived Part A split and preprocessing artifacts.

- `data/train.csv`, `data/test.csv`: the shared Part A split with source missing values retained.
- `data/train_imputed.csv`, `data/test_imputed.csv`: Part A training-only imputed outputs.
- `reports/partA_data_audit.md`: Part A evidence.
- `reports/partB_eta_model.md`: ETA modelling evidence.
- `reports/partB_cancel_risk.md`: cancellation Tasks 9–16 evidence.
- `reports/partC_customer_intelligence.md`: Part C segmentation, anomaly detection, and recommender evidence.
- `reports/partD_support_assistant.md`: Part D Tasks 1–6 triage, index, retrieval, threshold, guardrails, and judge evaluation evidence.
- `data/golden_set.json`: 16 retrieval evaluation questions.
- `data/oos_questions.json`: eight near-domain and far-domain unanswerable questions for the Task 4 guardrail.
- `models/eta_pipeline.joblib`: fitted ETA pipeline.
- `models/cancel_pipeline.joblib`: fitted leak-free default-logistic cancellation pipeline, with `build_features` as its first step.
- `models/cancel_threshold.json`: application threshold and OOF selection evidence; this is not embedded into estimator `predict()`.
- `models/cancel_mlp.pt`: PyTorch neural challenger state dict; the Stage 2 logistic model remains selected for production.
- `reports/partB_neural_challenger.md`: Tasks 17–21 training history and comparison evidence.
- `reports/cancel_cv_fold_results.csv` and `reports/cancel_threshold_sweep.csv`: reproducible cancellation comparison and threshold results.
- `chroma_store/`: persisted Task 2 help-center collection; ignored by Git and rebuilt with `scripts/partD_build_index.py`.

The saved models should only be loaded from trusted local artifacts. Model files are required to remain below 25 MB.

## Feature availability and limitations

Cancellation and ETA predictors exclude identifiers (`order_id`, `customer_id`), targets, post-outcome fields (`refund_issued`, `delivery_time_min`), and fields whose prediction-time availability is not established (`prep_time_min`, `rider_load`). The audit-derived `is_value_outlier` flag is also excluded. Restaurant frequency counts are learned from training data, and static restaurant metadata is joined by the shared feature builder.

The cancellation leakage demonstration intentionally includes `refund_issued` and `delivery_time_min` once for teaching purposes; it is not a production model. Test data is reserved for required reporting after feature, model, and threshold decisions are fixed. Synthetic data, static metadata, and offline evaluation limit how directly these results generalize to live operations.

## Part D completed scope

- Task 1 evaluates zero-shot and six-example few-shot ticket triage on the fixed 100-ticket sample.
- Task 2 indexes 18 help-center documents as normalized 384-dimensional embeddings with cosine distance.
- Task 3 measures dense cosine, positive-score BM25, RRF, and cross-encoder reranking on 16 golden questions. The cross-encoder has the best measured MRR (`0.861979`).
- Task 4 uses the Task 3 cross-encoder context path, a dense-cosine guardrail, the exact refusal response, and a threshold sweep. The selected threshold is `0.25` by combined correct behavior with lower-threshold tie-breaking.
- Task 5 implements two-level prompt-injection detection, harmful-content policy handling (supportive helpline response for self-harm, blocking violence/hate/harassment, allowing frustrated non-abusive requests), and PII/URL output sanitization.
- Task 6 evaluates all 16 golden answers against the five-dimension rubric (`prompts/judge_rubric.txt`) with a deterministic overlap-based judge, a 16-row component-wise failure table, and 8-answer human accuracy alignment (human-vs-judge MAE `0.75`, within-one-point share `75% (6/8)`, full test suite `47 passed`).

Tracking and evidence: [Capstone Progress Dashboard](docs/project_progress_dashboard.md), [Task Tracker](zomato_capstone_project_docs/TASK_TRACKER.md), and [Part D Support Assistant Report](reports/partD_support_assistant.md).

## Pending work

Remaining work is the final submission Git audit. Historical Docker and local API evidence is retained in [docs/verification_log.md](docs/verification_log.md); no Docker rebuild is claimed by the current remediation. Development dependencies are installed from `requirements.txt` into the project `.venv` when reproducing locally. The focused checks below do not require downloading support models when resource-dependent support calls are mocked.

## Part E serving, MLOps, and responsible AI

The FastAPI application implements `/`, `/health`, `/info`, `/predict/eta`, `/predict/cancel-risk`, and `/support/ask`. The ETA and cancellation pipelines plus `models/cancel_threshold.json` are loaded once during FastAPI lifespan startup. Pydantic validation enforces positive `items`, non-negative order value, positive distance, binary `promo_used`, and supported weather values. Input and output guardrails live in `app/guardrails.py`; the top-level `guardrails/` package re-exports the canonical checks. `tests/api_checks.py` checks valid endpoint responses, `422` validation, injection refusal, and five-row API/offline ETA and cancellation-probability parity.

### API examples

Start the service first with the Uvicorn command below. These examples use the actual request schema and a supported seconds-bearing timestamp; prediction values depend on the saved models and the supplied request.

```bash
curl http://127.0.0.1:8000/health
# Expected fields: {"status":"ok"}

curl http://127.0.0.1:8000/info
# Expected fields: model names, versions, and feature lists for eta and cancel

curl -X POST http://127.0.0.1:8000/predict/eta \
  -H 'Content-Type: application/json' \
  -d '{"restaurant_id":61,"order_ts":"2026-01-22 18:56:00","city":"Hyderabad","weather":"rain","payment_mode":"card","items":3,"order_value_inr":566.0,"distance_km":3.63,"promo_used":0}'
# Expected fields: eta_minutes, model_version

curl -X POST http://127.0.0.1:8000/predict/cancel-risk \
  -H 'Content-Type: application/json' \
  -d '{"restaurant_id":61,"order_ts":"2026-01-22 18:56:00","city":"Hyderabad","weather":"rain","payment_mode":"card","items":3,"order_value_inr":566.0,"distance_km":3.63,"promo_used":0}'
# Expected fields: cancel_probability, flag, threshold, model_version
```

Release gates are implemented in `mlops/pipeline_gates.py`: data quality, saved-model performance, and output validation. `mlops/monitoring.py` writes privacy-conscious JSONL prediction records and reports prediction counts, errors, cancellation flags over the most recent 100 predictions, and P50/P95/P99 latency. `mlops/drift.py` compares numeric inputs with KS/PSI and weather with categorical PSI for unshifted and deliberately shifted data.

Task 6 evidence is in `scripts/partE_responsible_ai.py` and `docs/decisions.md`. It includes city-level fairness diagnostics (not protected-group claims), the eight-file privacy inventory, `docs/model_card_eta.md`, `docs/model_card_cancel_risk.md`, decision records, and proposed cancellation-risk oversight bands. The bands are operational proposals, not experimentally validated intervention thresholds. Support answers depend on local ChromaDB/retrieval/model resources; unavailable resources are reported as HTTP `503` for allowed support requests. Prediction logs contain derived prediction fields only, never raw request bodies, identifiers, personal information, secrets, or API keys.

## Part E commands

Run from the repository root. The setup command installs the pinned development and runtime dependencies from `requirements.txt` into `.venv`; run it when preparing a fresh development environment. It was not rerun during this remediation.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Expected result: a project-local environment with the pinned requirements installed. Existing Part D model resources may still need to be present locally; no network/model download is performed by the API checks.

```bash
PYTHONPATH=. .venv/bin/python tests/api_checks.py
```

Expected result: endpoint, numeric and binary validation, five-row parity, injection-refusal, inference-error monitoring, and logging-failure resilience checks pass.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python -m pytest -q
```

Expected result: the complete test suite passes; the thread limits avoid the known native-library instability on this Mac.

```bash
PYTHONPATH=. .venv/bin/python -m mlops.pipeline_gates
PYTHONPATH=. .venv/bin/python -m mlops.pipeline_gates --fail-constant-feature
```

The first command should report three PASS results and exit `0`. The second uses an in-memory constant-feature fixture, should report a data-quality FAIL, and should exit nonzero.

```bash
PYTHONPATH=. .venv/bin/python mlops/drift.py
PYTHONPATH=. .venv/bin/python scripts/partE_responsible_ai.py
```

The drift command reports unshifted train/test results and a deliberately shifted comparison; the responsible-AI command reports city fairness metrics and oversight-band counts/costs.

```bash
PYTHONPATH=. .venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Expected result: Uvicorn serves the API on `0.0.0.0:8000`; support requests additionally require the local retrieval/model resources described above.

Docker packaging is defined by `Dockerfile` and `.dockerignore`. The Docker build and runtime were verified on December 10, 2026; the Dockerfile uses `--extra-index-url https://download.pytorch.org/whl/cpu` for CPU PyTorch dependencies:

```bash
docker build -t zomato-order-intelligence:latest .
docker run --name zomato-capstone --rm -p 8000:8000 zomato-order-intelligence:latest
```

Verified result: the image built successfully, a fresh `zomato-capstone` container started successfully, and Uvicorn served on port `8000`. The documented verification evidence is in [docs/verification_log.md](docs/verification_log.md).
