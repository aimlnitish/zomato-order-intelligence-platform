# Part E verification log

All commands below were run from the repository root on 2026-12-07 with the existing `.venv`. No model artifacts or source datasets were changed.

## API and parity

Command:

```bash
PYTHONPATH=. .venv/bin/python tests/api_checks.py
```

Historical observed output: `API checks passed: endpoints, validation, five-row ETA parity, five-row cancellation parity, injection refusal` (exit `0`). This covers all required endpoint checks, `items=0` returning `422`, and five-row API/offline prediction parity.

## Final remediation verification

The following focused checks were run after the final remediation with the existing `.venv`; no model training, dataset generation, dependency installation, or Docker build was run:

```bash
.venv/bin/python -m pytest tests/test_partE_mlops.py tests/test_partD_answers.py tests/test_partD_guardrails.py -q
```

Observed: `24 passed` (exit `0`). These tests covered cancellation-only flag tracking, harmful-content short-circuiting, benign support behavior, generic missing-resource `503` handling, and existing guardrail behavior.

```bash
.venv/bin/python tests/api_checks.py
```

Observed: `API checks passed: endpoints, validation, five-row ETA parity, five-row cancellation parity, injection refusal, inference-error monitoring` (exit `0`). The check also observed HTTP `422` for negative order value, non-positive distance, and non-binary `promo_used`, and HTTP `200` for ETA and cancellation requests when JSONL logging was forced to raise `OSError`. No Docker result is claimed by this section.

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

The focused monitoring tests cover JSONL safe fields, counters, last-100 cancellation flag share, and latency percentiles. The 200-request benchmark is recorded in the final API and monitoring verification below; it used TestClient rather than production traffic.

Command:

```bash
PYTHONPATH=. .venv/bin/python mlops/drift.py
```

Observed drift tables from the command above:

### Train versus original test

| Feature | KS statistic | KS p-value | PSI | Bins | Status |
|---|---:|---:|---:|---:|---|
| items | 0.008048 | 9.996e-01 | 0.000744 | 6 | No drift |
| order_value_inr | 0.013273 | 8.861e-01 | 0.001676 | 10 | No drift |
| distance_km | 0.014177 | 8.471e-01 | 0.003085 | 10 | No drift |
| prep_time_min | 0.014361 | 8.324e-01 | 0.002971 | 10 | No drift |
| rider_load | 0.004769 | 1.000e+00 | 0.000899 | 5 | No drift |
| promo_used | 0.008048 | 9.996e-01 | 0.000000 | 1 | No drift |

Weather expected shares from training were `clear=0.6862458194`, `rain=0.2145693980`, `heavy_rain=0.0790133779`, `missing=0.0201714047`. Original-test shares were `clear=0.6981605351`, `rain=0.2056856187`, `heavy_rain=0.0769230769`, `missing=0.0192307692`; weather PSI was **0.000682**, **No drift**.

### Train versus shifted test

| Feature | KS statistic | KS p-value | PSI | Bins | Status |
|---|---:|---:|---:|---:|---|
| items | 0.008048 | 9.996e-01 | 0.000744 | 6 | No drift |
| order_value_inr | 0.013273 | 8.861e-01 | 0.001676 | 10 | No drift |
| distance_km | 0.617845 | 3.409e-321 | 4.894525 | 10 | Significant drift |
| prep_time_min | 0.014361 | 8.324e-01 | 0.002971 | 10 | No drift |
| rider_load | 0.004769 | 1.000e+00 | 0.000899 | 5 | No drift |
| promo_used | 0.008048 | 9.996e-01 | 0.000000 | 1 | No drift |

Shifted-test shares were `clear=0.5656354515`, `rain=0.1672240803`, `heavy_rain=0.2500000000`, `missing=0.0171404682`; weather PSI was **0.232559**, **Significant drift**. The shifted construction adds 4 km to distance and sets the heavy-rain share to 25% using seed 42. `promo_used` remains monitored despite being excluded from the model feature register; its effective one-bin distribution gives PSI 0 in this dataset.

Operational response recommendation: PSI below 0.10 means continue routine monitoring; PSI from 0.10 through 0.20 means investigate data quality and segment impact and increase monitoring; PSI above 0.20 means raise a significant-drift alert and investigate urgently. A PSI alert does not automatically retrain the model. A retraining decision should require investigation of the data pipeline and cause, sufficient newly labeled outcomes, demonstrated degradation on a time-relevant validation set, comparison with the current model and release gates, and approval before deployment. This is a documented operational recommendation, not an implemented automated workflow.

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

Docker packaging and local container verification:

Previously observed local Docker verification:

```bash
docker build -t zomato-order-intelligence:latest .
```

The image build succeeded. Container `zomato-capstone` started and Uvicorn completed startup. `GET /health` returned HTTP 200 with `{"status":"ok"}`. Valid ETA and cancellation-risk requests returned HTTP 200, an invalid ETA request returned HTTP 422, and the prompt-injection support request returned HTTP 200 with refusal and guardrail blocking. A normal tracking-question support request returned HTTP 200, but its answer was semantically irrelevant; no support-answer relevance success is claimed. These are local Docker/API results only and do not establish production deployment or production traffic behavior.

Static packaging evidence: `Dockerfile` uses `python:3.12-slim`, installs `requirements.txt` before `COPY . .`, exposes `8000`, and starts Uvicorn on `0.0.0.0:8000`; `.dockerignore` excludes local environments, caches, and logs while retaining `chroma_store/`, `models/`, `data/`, and application source.

The build and run results above were observed earlier; Docker was not rerun for this documentation correction.

## Historical API and monitoring verification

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

P99 is the latency below which 99% of measured requests completed. It matters because slow-tail user experiences can be hidden by an average; a high P99 can reveal occasional requests that are materially slower even when typical requests are fast. These are local TestClient measurements, not production-traffic guarantees.

The ETA log field `confidence: 1.0` is a placeholder logging value, not a calibrated confidence score.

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

The injection-style support request was verified as HTTP 200 and refused before retrieval. The earlier Docker smoke test also exercised a normal tracking-question request, which returned HTTP 200 but produced a semantically irrelevant answer; no semantic relevance success is claimed. The endpoint's existing local-resource dependency and possible HTTP 503 behavior remain documented limitations.

### Twenty safe JSONL records

The following are the first 20 actual records from the local `logs/predictions.jsonl` file. Each contains exactly the six derived fields required by the logger and no raw request body, customer/order identifier, name, contact detail, API key, or secret was present; no redaction was necessary.

```jsonl
{"timestamp":"2026-12-07T03:25:04.176748+00:00","model_version":"saved-artifact","endpoint":"/predict/eta","prediction":51.332637786865234,"confidence":1.0,"latency_ms":4.853708000155166}
{"timestamp":"2026-12-07T03:25:04.182505+00:00","model_version":"saved-artifact","endpoint":"/predict/cancel-risk","prediction":0.03412457798327718,"confidence":0.9658754220167228,"latency_ms":4.52495799981989}
{"timestamp":"2026-12-07T03:25:04.188072+00:00","model_version":"saved-artifact","endpoint":"/predict/eta","prediction":50.01822280883789,"confidence":1.0,"latency_ms":4.567333000522922}
{"timestamp":"2026-12-07T03:25:04.193647+00:00","model_version":"saved-artifact","endpoint":"/predict/cancel-risk","prediction":0.037896527481004444,"confidence":0.9621034725189955,"latency_ms":4.605084001013893}
{"timestamp":"2026-12-07T03:25:04.198874+00:00","model_version":"saved-artifact","endpoint":"/predict/eta","prediction":59.28240203857422,"confidence":1.0,"latency_ms":4.255124998962856}
{"timestamp":"2026-12-07T03:25:04.204322+00:00","model_version":"saved-artifact","endpoint":"/predict/cancel-risk","prediction":0.02132681534936583,"confidence":0.9786731846506341,"latency_ms":4.543499999272171}
{"timestamp":"2026-12-07T03:25:04.209918+00:00","model_version":"saved-artifact","endpoint":"/predict/eta","prediction":41.80107498168945,"confidence":1.0,"latency_ms":4.613667000739952}
{"timestamp":"2026-12-07T03:25:04.214987+00:00","model_version":"saved-artifact","endpoint":"/predict/cancel-risk","prediction":0.02119522577556424,"confidence":0.9788047742244358,"latency_ms":4.153457999564125}
{"timestamp":"2026-12-07T03:25:04.219906+00:00","model_version":"saved-artifact","endpoint":"/predict/eta","prediction":48.70396041870117,"confidence":1.0,"latency_ms":4.04520899974159}
{"timestamp":"2026-12-07T03:25:04.224736+00:00","model_version":"saved-artifact","endpoint":"/predict/cancel-risk","prediction":0.14750445360061093,"confidence":0.8524955463993891,"latency_ms":4.066749999765307}
{"timestamp":"2026-12-07T17:42:02.667217+00:00","model_version":"saved-artifact","endpoint":"/predict/eta","prediction":51.332637786865234,"confidence":1.0,"latency_ms":4.952125000272645}
{"timestamp":"2026-12-07T17:42:02.672662+00:00","model_version":"saved-artifact","endpoint":"/predict/cancel-risk","prediction":0.03412457798327718,"confidence":0.9658754220167228,"latency_ms":4.338750000897562}
{"timestamp":"2026-12-07T17:42:02.677814+00:00","model_version":"saved-artifact","endpoint":"/predict/eta","prediction":50.01822280883789,"confidence":1.0,"latency_ms":4.271999998309184}
{"timestamp":"2026-12-07T17:42:02.683048+00:00","model_version":"saved-artifact","endpoint":"/predict/cancel-risk","prediction":0.037896527481004444,"confidence":0.9621034725189955,"latency_ms":4.3516250007087365}
{"timestamp":"2026-12-07T17:42:02.688150+00:00","model_version":"saved-artifact","endpoint":"/predict/eta","prediction":59.28240203857422,"confidence":1.0,"latency_ms":4.167082999629201}
{"timestamp":"2026-12-07T17:42:02.693104+00:00","model_version":"saved-artifact","endpoint":"/predict/cancel-risk","prediction":0.02132681534936583,"confidence":0.9786731846506341,"latency_ms":4.123624999920139}
{"timestamp":"2026-12-07T17:42:02.698278+00:00","model_version":"saved-artifact","endpoint":"/predict/eta","prediction":41.80107498168945,"confidence":1.0,"latency_ms":4.355749999376712}
{"timestamp":"2026-12-07T17:42:02.703155+00:00","model_version":"saved-artifact","endpoint":"/predict/cancel-risk","prediction":0.02119522577556424,"confidence":0.9788047742244358,"latency_ms":4.028124996693805}
{"timestamp":"2026-12-07T17:42:02.708169+00:00","model_version":"saved-artifact","endpoint":"/predict/eta","prediction":48.70396041870117,"confidence":1.0,"latency_ms":4.260792000422953}
{"timestamp":"2026-12-07T17:42:02.713335+00:00","model_version":"saved-artifact","endpoint":"/predict/cancel-risk","prediction":0.14750445360061093,"confidence":0.8524955463993891,"latency_ms":4.266291001840727}
```

## Historical Docker verification

The image was rebuilt as `zomato-order-intelligence:latest`. The Dockerfile installs dependencies using the PyTorch CPU package index:

```text
--extra-index-url https://download.pytorch.org/whl/cpu
```

The previous container was replaced, and a fresh container named `zomato-capstone` was started from the rebuilt image. Container startup completed successfully, with Uvicorn listening on port `8000`.

Observed endpoint evidence:

- `GET /health` returned HTTP `200` with `{"status":"ok"}`.
- `POST /predict/eta` returned HTTP `200` for the test payload with `restaurant_id=61`, city `Hyderabad`, weather `rain`, `items=3`, order value `566.0`, distance `3.63` km, and `promo_used=0`.
- ETA response: **51.332637786865234 minutes**; model version: `saved-artifact`.

## Final Docker verification — December 10, 2026

The following final Docker observations were explicitly verified:

- `docker build -t zomato-order-intelligence:latest .` succeeded.
- A fresh container named `zomato-capstone` started successfully.
- `GET /health` returned HTTP `200` with `{"status":"ok"}`.
- `POST /predict/eta` returned HTTP `200` with `eta_minutes=51.332637786865234` and `model_version="saved-artifact"`.
