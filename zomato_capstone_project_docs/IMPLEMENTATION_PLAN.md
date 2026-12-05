# Implementation Plan — 15-Day Target

## Target and deadline
- Personal completion target: **15 December 2026**.
- Contingency: **16–20 December 2026**.
- Official cutoff: **20 December 2026, 11:59 PM IST**.
- The PDF's suggested 20-day schedule is guidance, not graded; this plan compresses tasks while retaining all acceptance criteria.

## Work packages and dependencies
| WP | Scope | Depends on | Exit condition |
|---|---|---|---|
| WP0 | Repository, environment, generator, docs, Git | None | Reproducible skeleton and generated data |
| WP1 | Part A cleaning/audit/split | WP0 | All Part A assertions and report pass |
| WP2 | ETA regression | WP1 | ETA report, FINAL log row, model <25MB |
| WP3 | Cancellation + neural | WP1; reuse features | Stage 2 and 3 assertions, saved models/threshold |
| WP4 | Customer intelligence | WP0/WP1 | Part C report and all comparisons |
| WP5 | Support assistant | WP0 | Part D triage/index/retrieval/grounded-answer work; Tasks 5–6 guards and judge remain |
| WP6 | API/MLOps/responsible AI | WP2, WP3, WP5 | API parity, gates, monitoring, drift, fairness |
| WP7 | Full reproduction and submission | All | Fresh-clone run, complete `main`, final README |

## Current implementation status — 3 December 2026

| Work package | Status | Evidence / next action |
|---|---|---|
| WP0 | VERIFIED | Repository, environment, generator, and planning documents exist |
| WP1 | VERIFIED | Part A scripts and `reports/partA_data_audit.md` |
| WP2 | VERIFIED | ETA reports, experiment log, and `models/eta_pipeline.joblib` |
| WP3 Stage 2 | VERIFIED | Cancellation Tasks 9–16, `models/cancel_pipeline.joblib`, and `models/cancel_threshold.json` |
| WP3 Stage 3 | VERIFIED | PyTorch challenger, checkpoint reload, validation threshold, and test comparison |
| WP4 | VERIFIED | Part C segmentation, anomaly detection, item-based recommendation, report, and 13 automated tests |
| WP5 Tasks 1–4 | VERIFIED | Triage, 18-document Chroma index, four retrievers, grounded answers, OOS threshold sweep, and reports/tests |
| WP5 Tasks 5–6 | PENDING | Input/output guards, harmful-content handling, and judge evaluation |
| WP6 | PENDING | Part E API, MLOps, and responsible AI |
| WP7 | IN PROGRESS | Documentation update underway; Part D Tasks 5–6, Part E, model cards, decisions, fresh-clone reproduction, and Git audit remain |

## Daily schedule
| Day/date | Focus | Deliverable |
|---|---|---|
| 1 — Dec 1 | Finalize architecture, environment, repo skeleton, generator | WP0 baseline commit |
| 2 — Dec 2 | Cleaning and assertions | Part A cleaning outputs |
| 3 — Dec 3 | Split, outlier/imputation, merges, NumPy/Pandas, statistics | Part A complete |
| 4 — Dec 4 | ETA features, baseline, linear/KNN | ETA intermediate report |
| 5 — Dec 5 | Ridge/Lasso/ElasticNet, RF, XGBoost | ETA candidate results |
| 6 — Dec 6 | Searches, experiment log, final ETA model, residuals | Part B Stage 1 complete |
| 7 — Dec 7 | Cancellation baselines, leakage, logistic, CV comparison | Completed: Stage 2 candidate table |
| 8 — Dec 8 | Tree/pruning, cost threshold, SHAP | Completed: cancellation pipeline and threshold |
| 9 — Dec 9 | PyTorch challenger and model comparison | Completed: Stage 3 report and checkpoint |
| 10 — Dec 10 | KMeans, Dunn, profiles, PCA | Completed: K=3 segmentation and PCA |
| 11 — Dec 11 | Anomaly methods and recommender | Completed: anomaly sensitivity and item-based recommender |
| 12 — Dec 12 | Triage prompts, local/stub evaluation, embeddings/index | Completed: Part D Tasks 1–2 |
| 13 — Dec 13 | Retrieval comparisons, grounded answers, threshold sweep | Completed: Part D Tasks 3–4; Tasks 5–6 remain |
| 14 — Dec 14 | FastAPI, parity tests, Docker, release gates, monitoring | Part E API/MLOps |
| 15 — Dec 15 | Drift, fairness, privacy, docs, full end-to-end run | Feature-complete candidate |
| Dec 16–20 | Buffer, fresh-clone reproduction, defect fixes, Git audit, submission | Final public `main` |

Part D Tasks 1–4 are verified. Tasks 5–6 remain the next Part D workstream. Only one coding agent modifies the repository at a time; integrate early and do not defer integration to the end.

## Daily execution loop
1. Confirm scope and dependencies for the next module.
2. Give Codex one bounded implementation prompt.
3. Require Codex to run the module's scripts/tests and report exact commands/output.
4. ChatGPT checks outputs against `MASTER_REQUIREMENTS.md`.
5. Use Claude for independent review of high-risk logic only.
6. Fix findings with Codex as sole editor.
7. Update reports, task tracker and verification log.
8. Commit a meaningful checkpoint (at least five words in message).
9. Update remaining-day forecast.

## Priority policy
P0: mandatory acceptance criteria, leakage prevention, reproducibility, saved models, API parity, required reports.
P1: robust error handling, readable explanations, runtime efficiency.
P2: optional local LLM upgrade and polish only after P0/P1 pass.

## Scope control
If a component is slow or incompatible, use only fallbacks explicitly permitted by the assignment (deterministic LLM stub, TF-IDF dense retrieval, cross-encoder fallback where specified, Docker local-run alternative). Do not silently omit a task or invent a substitute that changes grading criteria.

## Git checkpoint plan
At minimum checkpoint after: WP0; Part A cleaning; Part A complete; ETA feature/baseline; ETA final; cancellation comparison; cancellation threshold/SHAP; neural challenger; Part C; Part D triage/index; Part D complete; API; MLOps/responsible AI; final reproduction. Spread at least 12 meaningful commits over 8 calendar days.
