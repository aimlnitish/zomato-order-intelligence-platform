# Zomato Order Intelligence Platform

An end-to-end synthetic food-delivery intelligence capstone covering data quality, delivery ETA regression, cancellation-risk classification, neural challenger, customer segmentation, anomaly detection, restaurant recommendation, support-ticket triage, policy retrieval, guarded support answers, FastAPI serving, monitoring, drift and responsible AI.

> **Project status:** Planning / architecture approved. Implementation has not started. This README will be completed with actual environment versions, commands, metrics and verification evidence as modules are implemented.

## Assignment and submission
- One public GitHub repository, branch `main`.
- Final URL format: `https://github.com/<username>/<repository>/tree/main`.
- Official deadline: 20 December 2026, 11:59 PM IST.
- No notebooks, plot files, screenshots, PDFs, slides, video or audio deliverables.
- Never commit API keys, tokens or passwords. No paid API is required.

## Architecture
Approved design: modular monolith, one Python repository and one FastAPI application. See `PROJECT_ARCHITECTURE.md`.

## Repository layout
The repository follows the assignment's required `data/`, `src/`, `scripts/`, `reports/`, `experiments/`, `models/`, `prompts/`, `app/`, `guardrails/`, `mlops/`, `tests/`, `docs/`, `logs/` and `chroma_store/` paths.

## Environment
Target hardware: Apple M5 Pro Mac mini, 32+ GB RAM, Apple Silicon. Use an isolated Python 3.12 environment if all required package wheels are compatible; otherwise use Python 3.11. Exact pins will be added after installation and smoke tests.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Install pinned dependencies after `requirements.txt` is finalized:

```bash
python -m pip install -r requirements.txt
```

## Reproduction commands
**To be filled only after scripts exist and have been run.** The final README will list every command in execution order, run from repository root with `PYTHONPATH=.`, and include the one-line output produced by each command.

Expected sequence:
1. Generate data.
2. Run Part A cleaning/audit.
3. Run ETA model.
4. Run cancellation model.
5. Run neural challenger.
6. Run Part C.
7. Build Part D index.
8. Run Part D evaluation.
9. Run Part E gates and drift/fairness.
10. Run API checks.
11. Build/run Docker where available.

## Free-path choices
- LLM: deterministic local stub as reliable baseline; optional local Qwen 2.5 0.5B if runtime is acceptable.
- Embeddings: compact local sentence-transformer; TF-IDF fallback if needed and documented.
- Vector database: local ChromaDB.
- Docker: local build; if unavailable, run Uvicorn locally and record the assignment-approved alternative.
- No paid hosted APIs or cloud dependencies.

## Run the API
Final command will be documented after implementation. Intended local entry point:

```bash
PYTHONPATH=. python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

## Reports and verification
All actual model results are in `reports/`. Reproduction evidence and sanitized API log samples are in `docs/verification_log.md`. Model cards and architecture decision records are in `docs/`.

## Data dictionary
The complete `orders.csv` data dictionary and one-line descriptions of every generated file will be added from the assignment and verified against the generated files.

## Security and limitations
Do not load untrusted joblib/pickle files. Prediction logs must not store raw request bodies, personal data or secrets. This is a synthetic educational system, not a production food-delivery service.
