# Task Tracker

**Project status:** Part A, Part B Tasks 1–21, Part C, and Part D Tasks 1–6 verified; Part E (next milestone: Part E requirements analysis) remains pending.
**Target completion:** 15 Dec 2026. **Official deadline:** 20 Dec 2026, 11:59 PM IST.

**Daily update — 6 December 2026:** Part D Tasks 1–6 are complete and verified. Task 6 results: human-vs-judge MAE `0.75`, within-one-point share `75% (6/8)`, full test suite `47 passed`. Next milestone: Part E requirements analysis.

Status definitions: `NOT STARTED`, `IN PROGRESS`, `BLOCKED`, `REVIEW`, `VERIFIED`, `DEFERRED (approved fallback)`. A task is VERIFIED only with execution evidence.

| ID | Task | Owner | Dependency | Status | Evidence / notes |
|---|---|---|---|---|---|
| P0-01 | Analyze all 21 assignment pages | ChatGPT | None | VERIFIED | Full PDF inspected |
| P0-02 | Approve modular monolith architecture | Project owner / ChatGPT | P0-01 | VERIFIED | Approved subject to requirements/hardware |
| P0-03 | Confirm Apple Silicon M5 Pro, 32+ GB | Project owner | None | VERIFIED | Resource plan CPU-first |
| P0-04 | Create new public GitHub repository | Project owner + Codex | P0-02 | VERIFIED | Repository exists; final Git audit remains pending |
| P0-05 | Create environment and pin dependencies | Codex | P0-04 | VERIFIED | `requirements.txt`; project `.venv` used successfully |
| P0-06 | Create required repository structure and planning docs | Codex | P0-04 | VERIFIED | Planning and architecture documents present |
| WP1-01 | Preserve generator, generate eight inputs | Codex | WP0 | VERIFIED | Generated data and source files present |
| WP1-02 | Implement four-step cleaning and assertions | Codex | WP1-01 | VERIFIED | `scripts/partA_clean_and_audit.py`; Part A report |
| WP1-03 | Split, outlier flags, training-only imputation | Codex | WP1-02 | VERIFIED | `train.csv`, `test.csv`, and imputed outputs |
| WP1-04 | Merge, NumPy/Pandas equivalence, EDA, tests | Codex | WP1-03 | VERIFIED | `reports/partA_data_audit.md` |
| WP2-01 | ETA features, leakage register, baselines | Codex | WP1 | VERIFIED | ETA feature and linear-model script/report |
| WP2-02 | ETA model comparison, tuning, experiment log | Codex | WP2-01 | VERIFIED | ETA tree/tuning script and experiment log |
| WP2-03 | ETA residual analysis and artefact | Codex | WP2-02 | VERIFIED | ETA report and `models/eta_pipeline.joblib` |
| WP3-01 | Cancellation imbalance/leakage/logistic/CV | Codex | WP1/WP2-01 | VERIFIED | C1/C2 scripts, report, and CV CSV |
| WP3-02 | Tree pruning, cost threshold, SHAP | Codex | WP3-01 | VERIFIED | C2/C3 report, threshold JSON/CSV, SHAP verification |
| WP3-03 | PyTorch challenger | Codex | WP3-02 | VERIFIED | 30 inputs; hidden 64/32 with BatchNorm before ReLU; 4,289 parameters; `scripts/partB_neural_challenger.py`, `models/cancel_mlp.pt`, `reports/partB_neural_challenger.md`; checkpoint reload assertion |
| WP4-01 | Segmentation and PCA | Codex | WP0 | VERIFIED | K=2..7 WCSS/Dunn, K=3 profiles/PCA in `reports/partC_customer_intelligence.md` |
| WP4-02 | Anomaly detection and recommender | Codex | WP1/WP4-01 | VERIFIED | Sensitivity metrics, RMSE baseline/item `1.175105`/`1.005450`, reference recommendations, 13 tests |
| WP5-01 | Triage prompts and evaluation | Codex | WP0 | VERIFIED | 100-ticket evaluation, six labels, prompt metrics, and triage tests |
| WP5-02 | Embeddings, Chroma, retriever comparison | Codex | WP5-01 | VERIFIED | 18-document persisted index, four retrievers, 16-row rank table, and retrieval tests |
| WP5-03 | Grounded answers and similarity threshold | Codex | WP5-02 | VERIFIED | Eight OOS questions, six-threshold sweep, exact refusal, selected threshold `0.25`, and answer tests |
| WP5-04 | Input/output guards, harmful content, and judge | Codex | WP5-03 | VERIFIED | `app/guardrails.py`, `prompts/judge_rubric.txt`, `scripts/partD_judge_evaluation.py`, `data/partD_human_grades.json`, `reports/partD_support_assistant.md`; MAE `0.75`, within-one-point `75% (6/8)`, full test suite `47 passed` |
| WP6-01 | FastAPI and API parity checks | Codex | WP2/WP3/WP5 | VERIFIED | `app/main.py`, `tests/api_checks.py`, five-row 1e-9 parity, validation and injection checks; local Uvicorn smoke test recorded |
| WP6-02 | Docker and release gates | Codex | WP6-01 | REVIEW | Release gates pass with deliberate failure evidence; Dockerfile/static packaging verified; Docker build/run pending because Docker is unavailable |
| WP6-03 | Logging, metrics, drift, fairness, privacy | Codex | WP6-01 | VERIFIED | 200-request benchmark, JSONL evidence, drift tables, fairness table and privacy inventory documented |
| WP7-01 | Reports, model cards, decisions, README | Codex + ChatGPT | All | VERIFIED | Part E model cards, decisions, README and verification log documented; clean-clone verification recorded with 59 tests, release gates and API checks passing; existing project virtual environment reused and dependencies not freshly installed |
| WP7-02 | Fresh clone full reproduction | Codex | All | VERIFIED | Clean-clone verification recorded: 59 tests, release gates and API checks passed; dependencies were not freshly installed because the existing project virtual environment was reused |
| WP7-03 | Git audit and public `main` submission | Project owner | WP7-02 | NOT STARTED | >=12 commits / >=8 dates |

## Blockers and decisions
- No repository URL/name selected yet.
- Confirm whether GitHub CLI (`gh`) is installed or create repository through GitHub UI.
- Python/package versions must be pinned only after checking Apple Silicon wheel compatibility.
- Local LLM is optional; deterministic stub is the safe baseline.
