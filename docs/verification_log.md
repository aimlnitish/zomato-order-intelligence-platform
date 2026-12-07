# Part E verification log

All commands below were run from the repository root on 2026-12-07 with the existing `.venv`. No model artifacts or source datasets were changed.

## API and parity

Command:

```bash
PYTHONPATH=. .venv/bin/python tests/api_checks.py
```

Observed output: `API checks passed: endpoints, validation, five-row ETA parity, five-row cancellation parity, injection refusal` (exit `0`). This covers all required endpoint checks, `items=0` returning `422`, and five-row API/offline prediction parity.

## Release gates

Command:

```bash
PYTHONPATH=. .venv/bin/python -m mlops.pipeline_gates
```

Observed: data-quality PASS (minority share `0.065`), model-performance PASS (ETA RMSE `6.170999`, cancellation PR-AUC `0.247160`), and output-validation PASS (exit `0`).

Deliberate failure command:

```bash
PYTHONPATH=. .venv/bin/python -m mlops.pipeline_gates --fail-constant-feature
```

Observed: data-quality FAIL (`eta contains a constant model feature`), other gates PASS, exit `1`.

## Monitoring and drift

The focused monitoring tests cover JSONL safe fields, counters, last-100 cancellation flag share, and latency percentiles. A separate 200-request latency benchmark was not run; this remains a manual verification item.

Command:

```bash
PYTHONPATH=. .venv/bin/python mlops/drift.py
```

Observed unshifted train/test: all six numeric features and weather were `No drift`; weather PSI was `0.000682`. Observed deliberately shifted test (`+4 km`, `25% heavy_rain`): distance PSI `4.894525` and weather PSI `0.232559`, both `Significant drift`.

## Responsible AI

Command:

```bash
PYTHONPATH=. .venv/bin/python scripts/partE_responsible_ai.py
```

Observed: demographic-parity difference `0.0931321261`, equal-opportunity difference `0.3605015674`, selection ratio `0.6209739054`; oversight classification costs were ₹8,880, ₹3,915, and ₹1,305, totaling ₹14,100 across 2,392 test orders. The eight-file privacy inventory is documented in `docs/decisions.md`; no identifiers are logged by the monitoring function.

## Tests

Focused Task 6 verification:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python -m pytest -q tests/test_partE_responsible_ai.py
```

Observed: `4 passed`.

Full suite:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python -m pytest -q
```

Observed: `59 passed, 4 warnings`. Warnings were existing sklearn KMeans convergence warnings in Part C tests.

Packaging smoke checks:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -c 'import torch, xgboost; print(torch.__version__, torch.cuda.is_available(), xgboost.__version__)'
```

Observed: PyTorch `2.15.0`, CUDA `False`, XGBoost `3.4.1`; no `libgomp` addition was needed. Requirements are pinned. `.gitignore` excludes `.venv/`, `venv/`, caches, ChromaDB, `logs/`, and `prediction_logs/`.

Docker availability and packaging check:

```bash
docker --version
```

Observed: Docker executable unavailable (`command not found`). Static inspection confirmed `Dockerfile` uses `python:3.12-slim`, installs `requirements.txt` before `COPY . .`, exposes `8000`, and starts Uvicorn on `0.0.0.0:8000`; `.dockerignore` excludes local environments, caches, logs, and ChromaDB while retaining `models/`, `data/`, and application source. No successful container build/run is claimed.

Manual commands still required when Docker is available:

```bash
docker build -t zomato-order-intelligence-api .
docker run --rm -p 8000:8000 zomato-order-intelligence-api
```

## Final API and monitoring verification

### 200-request TestClient benchmark

The existing `mlops.monitoring` implementation was reset and exercised through FastAPI `TestClient`; no second metrics system or raw request logging was used. The benchmark sent 100 valid ETA requests followed by 100 valid cancellation-risk requests using rows from `data/test.csv`.

Observed results:

- Requests: **200** total — 100 ETA and 100 cancellation-risk.
- Successful requests: **200**.
- Failed requests: **0**.
- Monitoring `total_predictions`: **200**.
- Monitoring `total_prediction_errors`: **0**.
- Last-100 cancellation-risk flagged share: **0.20** (20 flagged of 100).
- Client-observed request latency: P50 **4.741041 ms**, P95 **5.155542 ms**, P99 **5.699812 ms**.
- Existing monitoring internal prediction latency: P50 **3.972729 ms**, P95 **4.283526 ms**, P99 **4.717591 ms**.

The current API records monitoring errors only when a caller invokes `record_prediction(error=True)`; valid endpoint requests do not error, so this benchmark observed zero errors. HTTP validation failures are not currently added to the prediction error counter.

### Uvicorn startup and smoke test

Command used:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

The first sandboxed bind attempt was denied with `operation not permitted` after application startup completed. The same command was then run with local elevated execution permission; Uvicorn started successfully and loaded the saved pipelines and threshold.

Using `curl` against the running process returned:

- `GET /` → `{"message":"Zomato Order Intelligence API"}`
- `GET /health` → `{"status":"ok"}`
- `GET /info` → model information for `eta_pipeline` and `cancel_pipeline`, both version `saved-artifact`.

The server was stopped cleanly with Ctrl-C; Uvicorn logged normal shutdown and application shutdown completion.
