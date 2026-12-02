# Task Tracker

**Project status:** Planning / architecture approved. **Coding has not started.**  
**Target completion:** 15 Dec 2026. **Official deadline:** 20 Dec 2026, 11:59 PM IST.

Status definitions: `NOT STARTED`, `IN PROGRESS`, `BLOCKED`, `REVIEW`, `VERIFIED`, `DEFERRED (approved fallback)`. A task is VERIFIED only with execution evidence.

| ID | Task | Owner | Dependency | Status | Evidence / notes |
|---|---|---|---|---|---|
| P0-01 | Analyze all 21 assignment pages | ChatGPT | None | VERIFIED | Full PDF inspected |
| P0-02 | Approve modular monolith architecture | Project owner / ChatGPT | P0-01 | VERIFIED | Approved subject to requirements/hardware |
| P0-03 | Confirm Apple Silicon M5 Pro, 32+ GB | Project owner | None | VERIFIED | Resource plan CPU-first |
| P0-04 | Create new public GitHub repository | Project owner + Codex | P0-02 | NOT STARTED | Repository name/URL to confirm |
| P0-05 | Create environment and pin dependencies | Codex | P0-04 | NOT STARTED | Test package wheel compatibility |
| P0-06 | Create required repository structure and planning docs | Codex | P0-04 | NOT STARTED | This planning pack is initial baseline |
| WP1-01 | Preserve generator, generate eight inputs | Codex | WP0 | NOT STARTED | Verify outputs and self-report |
| WP1-02 | Implement four-step cleaning and assertions | Codex | WP1-01 | NOT STARTED | Compare reference row/missing counts |
| WP1-03 | Split, outlier flags, training-only imputation | Codex | WP1-02 | NOT STARTED | Four saved datasets |
| WP1-04 | Merge, NumPy/Pandas equivalence, EDA, tests | Codex | WP1-03 | NOT STARTED | Part A report |
| WP2-01 | ETA features, leakage register, baselines | Codex | WP1 | NOT STARTED | Rank and pipeline checks |
| WP2-02 | ETA model comparison, tuning, experiment log | Codex | WP2-01 | NOT STARTED | >=12 rows, one FINAL test row |
| WP2-03 | ETA residual analysis and artefact | Codex | WP2-02 | NOT STARTED | <25MB, hash, five predictions |
| WP3-01 | Cancellation imbalance/leakage/logistic/CV | Codex | WP1/WP2-01 | NOT STARTED | Five approach table |
| WP3-02 | Tree pruning, cost threshold, SHAP | Codex | WP3-01 | NOT STARTED | OOF threshold, additivity |
| WP3-03 | PyTorch challenger | Codex | WP3-02 | NOT STARTED | Checkpoint reload assertion |
| WP4-01 | Segmentation and PCA | Codex | WP0 | NOT STARTED | K=2..7 metrics |
| WP4-02 | Anomaly detection and recommender | Codex | WP1/WP4-01 | NOT STARTED | Metrics and top-5 lists |
| WP5-01 | Triage prompts and evaluation | Codex | WP0 | NOT STARTED | Exactly 100 tickets |
| WP5-02 | Embeddings, Chroma, retriever comparison | Codex | WP5-01 | NOT STARTED | 16-row rank table |
| WP5-03 | RAG, threshold, guardrails, judge | Codex | WP5-02 | NOT STARTED | OOS, attack/benign and judge tables |
| WP6-01 | FastAPI and API parity checks | Codex | WP2/WP3/WP5 | NOT STARTED | TestClient startup and 1e-9 parity |
| WP6-02 | Docker and release gates | Codex | WP6-01 | NOT STARTED | Pass/fail evidence |
| WP6-03 | Logging, metrics, drift, fairness, privacy | Codex | WP6-01 | NOT STARTED | 200 requests and required tables |
| WP7-01 | Reports, model cards, decisions, README | Codex + ChatGPT | All | NOT STARTED | All actual results |
| WP7-02 | Fresh clone full reproduction | Codex | All | NOT STARTED | Verification log |
| WP7-03 | Git audit and public `main` submission | Project owner | WP7-02 | NOT STARTED | >=12 commits / >=8 dates |

## Blockers and decisions
- No repository URL/name selected yet.
- Confirm whether GitHub CLI (`gh`) is installed or create repository through GitHub UI.
- Python/package versions must be pinned only after checking Apple Silicon wheel compatibility.
- Local LLM is optional; deterministic stub is the safe baseline.
