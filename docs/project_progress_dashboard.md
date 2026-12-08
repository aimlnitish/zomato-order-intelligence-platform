# Zomato Order Intelligence Platform
## Capstone Project Progress Dashboard

**Snapshot:** 7 December 2026
**Repository:** `aimlnitish/zomato-order-intelligence-platform`  
**Branch:** `main`  
**Official deadline:** 20 December 2026, 11:59 PM IST

This dashboard records implementation evidence, not a fabricated completion percentage.

## Daily progress — 7 December 2026

Part E Tasks 1–7 have been implemented, tested and documented. The Part E work was committed to `main` as:

`23ec852 Complete Part E API MLOps and responsible AI`

The complete automated test suite reports `59 passed, 4 warnings`. The four warnings are existing scikit-learn KMeans convergence warnings.

The project now covers Parts A–E. Remaining work is focused on the final Part E evidence audit, Git calendar-day compliance, reproduction checks and submission preparation.

## Status at a glance

| Workstream | Status | Evidence |
|---|---|---|
| Requirements, architecture, environment and generator | 🟢 Complete | Planning documents, pinned requirements, generated data |
| Part A — Tasks A1–A2 | 🟢 Complete | `scripts/partA_clean_and_audit.py`, `scripts/partA_analysis.py`, `reports/partA_data_audit.md` |
| Part B Stage 1 — ETA Tasks 1–8 | 🟢 Complete | ETA scripts, `reports/partB_eta_model.md`, `models/eta_pipeline.joblib` |
| Part B Stage 2 — cancellation Tasks 9–16 | 🟢 Complete | Cancellation scripts, `reports/partB_cancel_risk.md`, pipeline and threshold artifacts |
| Part B Stage 3 — neural challenger Tasks 17–21 | 🟢 Complete | `scripts/partB_neural_challenger.py`, `reports/partB_neural_challenger.md`, `models/cancel_mlp.pt` |
| Part C — customer intelligence | 🟢 Complete | `scripts/partC_customer_intelligence.py`, `reports/partC_customer_intelligence.md`, automated tests |
| Part D Tasks 1–4 — triage, index, retrieval, grounded answers | 🟢 Complete | `reports/partD_support_assistant.md`, Part D scripts and focused tests |
| Part D Tasks 5–6 — guards and judge evaluation | 🟢 Complete | `app/guardrails.py`, `prompts/judge_rubric.txt`, `scripts/partD_judge_evaluation.py`, `data/partD_human_grades.json`; MAE `0.75`, within-one-point share `75% (6/8)` |
| Part E Task 1 — FastAPI | 🟢 Implemented and tested | `app/main.py`, `tests/api_checks.py`; endpoint, validation, prediction-parity and injection-refusal checks |
| Part E Task 2 — packaging and Docker | 🟡 Implemented; Docker verification pending | `requirements.txt`, `Dockerfile`, `.dockerignore`, `.gitignore`; Docker unavailable in current environment |
| Part E Task 3 — release gates | 🟢 Implemented and tested | `mlops/pipeline_gates.py`; all gates pass and deliberate failure case verified |
| Part E Task 4 — logging and monitoring | 🟢 Implemented and tested | `mlops/monitoring.py`, API logging integration; 200 simulated requests, zero errors |
| Part E Task 5 — drift monitoring | 🟢 Implemented and tested | `mlops/drift.py`, `tests/test_partE_drift.py`; reference and shifted-data comparisons |
| Part E Task 6 — responsible AI | 🟢 Implemented; final evidence audit pending | `scripts/partE_responsible_ai.py`, two model cards, `docs/decisions.md`, responsible-AI tests |
| Part E Task 7 — README and Git | 🟡 Mostly complete | README updated; Part E commit created; eight-distinct-calendar-day requirement still needs one more day |
| Fresh-clone reproduction and final submission audit | ⚪ Pending | Fresh dependency installation and final end-to-end audit not yet completed |

## Completed Part B evidence

- ETA: `models/eta_pipeline.joblib` and `reports/partB_eta_model.md`.
- Cancellation comparison: `reports/cancel_cv_fold_results.csv` and the Task 12–13 sections of `reports/partB_cancel_risk.md`.
- Cancellation threshold: `reports/cancel_threshold_sweep.csv` and `models/cancel_threshold.json` with application threshold `0.10`.
- Cancellation explainability: Task 15 SHAP evidence in `reports/partB_cancel_risk.md`.
- Final cancellation pipeline: `models/cancel_pipeline.joblib`, with `build_features` as its first step.
- Neural challenger: 4,289 parameters, best validation PR-AUC `0.212802`, checkpoint `models/cancel_mlp.pt`, and test comparison in `reports/partB_neural_challenger.md`.
- Final cancellation comparison: Stage 2 Logistic Regression test PR-AUC `0.247160`, recall `0.528662`, cost `₹5,894.65`/1,000; neural challenger PR-AUC `0.242167`, recall `0.331210`, cost `₹6,358.70`/1,000. Logistic Regression remains selected.
- Neural architecture: 30 inputs → Linear(64) → BatchNorm → ReLU → Linear(32) → BatchNorm → ReLU → one output logit. The neural model is an experimental challenger and does not replace the Stage 2 pipeline or threshold artifact.
- Part C: K=3 selected; Isolation Forest contamination 0.01 selected; recommender RMSE improved from `1.175105` baseline to `1.005450`; expected top-five recommendation IDs for users 1, 2, and 3 validated.

## Completed Part D evidence

- Ticket triage: Qwen2.5-0.5B-Instruct; few-shot accuracy `0.72`, invalid-output rate `0.15` on the evaluated sample.
- Retrieval: persisted Chroma help-center index, dense retrieval, BM25, reciprocal-rank fusion and cross-encoder reranking evaluated.
- Retrieval evaluation: cross-encoder MRR `0.861979`; RRF Hit@3 `0.875`.
- Grounded answers: similarity threshold `0.25`; out-of-scope questions evaluated.
- Guardrails: input, harmful-content and output-sanitization checks implemented and evaluated.
- Judge evaluation: five evaluation dimensions; human-vs-judge MAE `0.75`, within-one-point share `75% (6/8)`.
- Part D report: `reports/partD_support_assistant.md`.
- Full test suite at the end of Part D: `47 passed`.

## Completed Part E evidence

### Task 1 — API

- FastAPI application: `app/main.py`.
- Required endpoints implemented: `/`, `/health`, `/info`, `/predict/eta`, `/predict/cancel-risk`, `/support/ask`.
- Pydantic request validation implemented.
- Models load at application startup.
- Prediction endpoints use the saved pipelines and embedded feature-frequency counts.
- Five-row ETA and cancellation prediction parity with offline pipeline results verified within `1e-9`.
- Invalid item count returns HTTP `422`.
- Prompt-injection support request is refused.
- API verification script: `tests/api_checks.py`.

### Task 2 — Packaging

- Pinned dependencies in `requirements.txt`.
- `.gitignore` and `.dockerignore` updated.
- `Dockerfile` created using Python slim base image and Uvicorn.
- PyTorch CPU and XGBoost imports verified in the current environment.
- Docker is not installed in the current environment; image build and container execution remain unverified.

### Task 3 — Release gates

- Data-quality, model-performance and output-validation gates implemented in `mlops/pipeline_gates.py`.
- All three gates pass on the project data and saved models.
- Deliberate constant-feature failure returns a nonzero exit status and reports the failure reason.

### Task 4 — Logging and monitoring

- Structured JSONL prediction logging integrated with the API.
- Monitoring counters, cancellation-risk flagged-share gauge and latency measurements implemented.
- 200 simulated TestClient requests completed successfully with zero errors.
- Client latency: P50 `4.74 ms`, P95 `5.16 ms`, P99 `5.70 ms`.

### Task 5 — Drift monitoring

- KS two-sample test and PSI implemented for the required numerical features.
- Weather PSI includes the categories `clear`, `rain`, `heavy_rain` and `missing`.
- Unshifted train-versus-test comparison shows no feature with PSI above `0.2`.
- Shifted distance feature PSI: `4.894525` — significant drift.
- Shifted weather PSI: `0.232559` — significant drift.
- `promo_used` correctly produces one bin and PSI `0`.

### Task 6 — Responsible AI

- City-level selection rate, TPR, FPR and precision evaluated at the cancellation threshold.
- Demographic parity difference: `0.093132`.
- Equal opportunity difference: `0.360502`.
- Selection ratio: `0.620974`, below the `0.80` review threshold.
- Privacy inventory and pseudonymization/anonymization explanations documented.
- Model cards created:
  - `docs/model_card_eta.md`
  - `docs/model_card_cancel_risk.md`
- Decision log and risk register created in `docs/decisions.md`.
- Human-oversight bands and associated cost calculations documented.

### Task 7 — README and Git

- README updated with Part E project scope, reproduction guidance and API information.
- `docs/verification_log.md` updated with implementation and verification evidence.
- Part E commit: `23ec852 Complete Part E API MLOps and responsible AI`.
- Commit date: 7 December 2026.

## Current repository scope

The completed system covers the offline Part A/Part B/Part C modelling workflow, Part D Tasks 1–6 (ticket triage, persisted help-center RAG index, retrieval comparisons, grounded-answer similarity guardrail, input/output/harmful-content guardrails, and five-dimension judge evaluation with human alignment), and Part E (FastAPI serving, packaging, release gates, logging, monitoring, drift detection, responsible-AI evaluation and documentation).

The full automated test suite currently reports `59 passed, 4 warnings`.

## Planned remaining sequence

1. **Part E evidence audit:** Verify every assignment requirement against the committed implementation and `docs/verification_log.md`, including the required 20 safe sample log lines, complete privacy inventory, model-card sections and human-oversight assumptions.
2. **Git audit:** Confirm the number of meaningful commits and distinct commit dates. The reviewed history contains commits on 1–7 December, giving seven distinct calendar days. The assignment requires at least eight.
3. **Docker verification:** Build and run the container if Docker becomes available. Otherwise retain the documented environment limitation; do not claim a successful build.
4. **Reproduction review:** Check README commands and, if practical, validate dependency installation in a fresh environment.
5. **Final test run:** Re-run the full suite with the required thread limits and retain the output in the verification record.
6. **Final repository audit:** Review the working tree and preserve unrelated changes.
7. **Submission preparation:** Prepare the final demonstration flow and ensure all required reports and evidence are present.

## Git and submission requirement

The assignment requires at least 12 meaningful commits across at least 8 distinct calendar days between 1 and 20 December 2026.

The reviewed Git history includes commits on 1, 2, 3, 4, 5, 6 and 7 December — seven distinct calendar days. The requirement is therefore **not yet confirmed complete**. One genuine, meaningful milestone commit on a later date is still needed.

Latest Part E commit:

The Part E commit was successfully pushed to `origin/main` on 7 December 2026.

Latest published commit:

`23ec852 Complete Part E API MLOps and responsible AI`

## Known limitations and repository notes

- Docker is not installed in the current development environment; Docker build and runtime checks have not been performed.
- Pinned dependency installation has not been independently verified in a fresh environment.
- The support-answer endpoint may return HTTP `503` when local retrieval or generation resources are unavailable. Prompt-injection refusal is verified independently.
- The city-level cancellation selection ratio is below the review threshold and should be discussed transparently in the final presentation.
- At the time of the Part E commit, the following unrelated local working-tree items were intentionally left outside that commit:

    - reports/partA_data_audit.md — modified.

    - neural_run.log — untracked.

These items remain separate from the published Part E changes and should not be discarded or staged without review.

## Next milestone

**Objective:** Complete the final assignment-compliance audit and submission-readiness checks.

**Definition of done:**

1. Every assignment requirement has explicit evidence in code, tests or documentation.
2. The final automated test suite passes.
3. Git history satisfies the eight-distinct-calendar-day requirement and meaningful-commit requirement.
4. README reproduction instructions are complete and clear.
5. Docker and fresh-environment limitations are accurately documented.
6. Final demonstration and submission materials are ready.

**Overall assessment:** Parts A–E have been implemented. The remaining effort is concentrated on verification, evidence completeness, Git compliance and final delivery preparation.