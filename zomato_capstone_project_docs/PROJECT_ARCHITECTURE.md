# Project Architecture — Zomato Order Intelligence Platform

## Status
**Approved baseline architecture.** Part A, Part B Tasks 1–21, Part C customer intelligence, and Part D Tasks 1–4 are implemented and validated; Part D Tasks 5–6 and Part E remain planned.

## Architecture decision
Use a **modular monolith**: one Python repository, reusable importable modules, runnable scripts per Part, and one FastAPI application. Do not use microservices, hosted databases, paid APIs, experiment-tracking SaaS or cloud infrastructure. This directly matches the single-repository submission and minimizes integration overhead.

## Logical data flow
1. `data/generate_data.py` creates the deterministic synthetic inputs.
2. Part A cleans `orders.csv`, asserts data quality, creates one stratified train/test split, training-only outlier flags/imputation, audit tables and reports. The resulting `data/train.csv`, `data/test.csv`, `data/train_imputed.csv`, and `data/test_imputed.csv` are the shared Part B inputs.
3. Part B consumes the exact Part A split:
   - ETA pipeline and report; saved as `models/eta_pipeline.joblib`.
   - Cancellation pipeline and report; saved as `models/cancel_pipeline.joblib`.
   - OOF cost threshold; saved separately as `models/cancel_threshold.json` and applied by the future application layer.
   - PyTorch neural challenger using Stage 2 preprocessing: 30 inputs, hidden layers 64 and 32 with BatchNorm before ReLU, and one output logit; 4,289 parameters saved as `models/cancel_mlp.pt`. It is retained as an experimental challenger rather than the selected production model.
4. Part C consumes customer, cleaned orders, anomaly truth and interactions. It implements K=3 customer segmentation, anomaly detection with Isolation Forest contamination 0.01, and item-based recommendations; `reports/partC_customer_intelligence.md` records the results and 13 automated tests pass.
5. Part D consumes tickets, help-center corpus, golden set, and OOS questions:
   - Tasks 1–4 implement triage prompts/evaluation, a persisted 18-document Chroma index, dense/BM25/RRF/cross-encoder retrieval, grounded answers, and a dense-cosine threshold guardrail.
   - Task 4 selects threshold `0.25` from the 16-golden/8-OOS combined sweep and uses the exact refusal response required by the assignment.
   - Tasks 5–6 input/output guards, harmful-content handling, and judge evaluation remain pending.
6. Part E loads saved Part B pipelines and Part D functions in one FastAPI app; adds release gates, monitoring, drift and fairness checks.
7. Final reproduction scripts rebuild all generated artefacts from repository-root commands.

## Component boundaries
- `src/cleaning.py`: Part A cleaning, outlier flagging, imputation.
- `src/features.py`: shared training/inference feature engineering and preprocessing helpers. `build_features(df, freq_counts)` must be the first saved pipeline step exactly as the assignment specifies.
- `scripts/`: orchestration/entry points; no giant monolithic script.
- `app/`: API routes, request/response schemas and service orchestration.
- `guardrails/`: top-level input/output checks; not nested in `app/`.
- `mlops/`: release gates, metrics/logging, drift calculations.
- `models/`: saved model artefacts; never load untrusted pickle/joblib files.
- `prompts/`: version-controlled triage and grounded-answer prompt templates.
- `reports/`: generated Markdown evidence and analysis.
- `docs/`: verification log, model cards and decision records.
- `chroma_store/`, `logs/`: runtime outputs, gitignored and reproducible.

## API contract
- `GET /`: welcome response.
- `GET /health`: `{"status":"ok"}`.
- `GET /info`: model names, versions and feature lists.
- `POST /predict/eta`: `eta_minutes`, `model_version`.
- `POST /predict/cancel-risk`: `cancel_probability`, threshold-based `flag`, threshold and model version.
- `POST /support/ask`: answer, refused flag, sources and guardrail decisions.
- Pydantic validates required fields and domain constraints; load models once at startup.
- Offline and API predictions must match within 1e-9 for five fully populated test rows.

## Data and leakage controls
- Part A split is the sole Part B split.
- Any imputation, scaling, encoding, frequency counts, feature selection and tuning are fitted using training data only.
- ETA has one 80/20 validation split within training, reused for RF comparison and XGBoost early stopping.
- Cancellation threshold is chosen from training out-of-fold probabilities only.
- Test set is reserved for final reporting after choices are fixed.
- `refund_issued`, `cancelled`, target and `order_id` are not model predictors; Stage 2 separately reports a deliberate leakage demonstration using `refund_issued` and `delivery_time_min`.
- Make and document the assignment-required order-time availability decision for `prep_time_min` and `rider_load`; use the same feature list for serving.
- All reports state the data hash/version where relevant.

## Compute/resource strategy for Apple Silicon Mac mini (M5 Pro, 32+ GB)
- Use Python 3.12 (subject to package-wheel compatibility check) in a dedicated project virtual environment.
- Use CPU-first scikit-learn, XGBoost and PyTorch defaults. Avoid parallel jobs that saturate memory; set conservative `n_jobs` and avoid nested parallelism.
- Prefer batch jobs with bounded tree sizes, compression and saved intermediate artefacts.
- Use the assignment-approved deterministic LLM stub as the reliable baseline. Optionally test a small local Qwen 2.5 0.5B model only after core functionality works; use local inference, deterministic decoding and no paid API. Do not make the project depend on a model download or a long-running LLM process.
- For embeddings, begin with a compact sentence-transformer model and cache locally. If model download/runtime is a blocker, use the assignment-permitted TF-IDF dense-retrieval fallback.
- Use Chroma in-process with local persistence; rebuild via `scripts/partD_build_index.py`.
- Docker image uses CPU-only PyTorch wheels to avoid CUDA payload.
- Do not use GPU/MPS-specific code unless it provides a measured benefit and is reproducible; CPU is explicitly sufficient per assignment.
- Do not run all expensive model searches concurrently. Execute sequentially and persist results.
- Keep models under 25 MB and verify file sizes before committing.

## Architecture decisions / constraints
1. No microservices: unnecessary for one local capstone API.
2. No hosted services: assignment has free offline paths and requires no API key.
3. No notebooks or plots: explicitly prohibited as deliverables.
4. One canonical feature path: shared FunctionTransformer in both saved pipelines.
5. Reports are generated from actual script outputs, never manually invented.
6. Local Qwen, sentence-transformer, and cross-encoder models are used by the completed Part D Tasks 1–4 local evaluation path; no paid API is used.
7. Git `main` is the final source of truth; all work merged before deadline.
