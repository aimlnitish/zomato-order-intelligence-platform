# Part E — Serving, MLOps, Monitoring and Responsible AI

This report records verified local Part E evidence. It does not claim production deployment, production traffic, calibrated ETA confidence, or automated retraining.

## 1. API serving and request validation

`app/main.py` implements `GET /`, `GET /health`, `GET /info`, `POST /predict/eta`, `POST /predict/cancel-risk`, and `POST /support/ask`. FastAPI lifespan startup loads `models/eta_pipeline.joblib`, `models/cancel_pipeline.joblib`, and `models/cancel_threshold.json` once. Pydantic rejects extra fields, requires `items >= 1`, accepts only `clear`, `rain`, or `heavy_rain`, and validates the seconds-bearing timestamp format used by the API checks.

The saved pipelines receive the raw request columns and execute their embedded `src.features.build_features` transformer, including training-derived restaurant frequency counts. `tests/api_checks.py` verifies valid endpoint responses, `items=0` HTTP 422, prompt-injection refusal, and five-row ETA and cancellation probability parity with direct offline pipelines within `1e-9`.

## 2. Packaging and Docker

`requirements.txt` is pinned. `Dockerfile` uses `python:3.12-slim`, installs dependencies before copying project files, exposes port 8000, and starts Uvicorn on `0.0.0.0:8000`. `.dockerignore` excludes local environments, caches, logs, and temporary files while retaining `chroma_store/`, model artifacts, data, and application source required by support retrieval and prediction serving.

Manual local Docker verification succeeded: `docker build -t zomato-order-intelligence:latest .` completed successfully; container `zomato-capstone` started and Uvicorn completed startup. `GET /health` returned HTTP 200 with `{"status":"ok"}`. Valid ETA and cancellation-risk requests returned HTTP 200, an invalid ETA request returned HTTP 422, and the prompt-injection support request returned HTTP 200 with refusal and guardrail blocking. A normal tracking-question support request returned HTTP 200, but its answer was semantically irrelevant; this is a relevance limitation, not a passed support-answer relevance test. These are verified local Docker/API results and do not establish production deployment or production traffic behavior.

## 3. Release gates

`mlops/pipeline_gates.py` implements independent data-quality, model-performance, and output-validation gates. The passing run reported:

- Data quality: PASS; binary target, no post-imputation missing values, expected transformed feature counts, no constant features, minority share `0.065`.
- Model performance: PASS; ETA RMSE `6.170999`, cancellation PR-AUC `0.247160` versus target `0.131271`, no NaN probabilities.
- Output validation: PASS; cancellation labels binary and ETA predictions strictly positive.

`--fail-constant-feature` uses an in-memory fixture, reports `eta contains a constant model feature`, and exits `1`. The minority share policy is `5%` in the current implementation; this is a configurable policy recommendation for naturally rare events, not a changed model threshold.

## 4. Logging and monitoring

Each successful prediction writes one JSONL record with `timestamp`, `model_version`, `endpoint`, `prediction`, `confidence`, and `latency_ms`. Request bodies, identifiers, personal information, secrets, and API keys are not logged. The ETA `confidence: 1.0` value is a placeholder logging value, not calibrated confidence.

The TestClient benchmark sent 100 ETA and 100 cancellation-risk requests: 200 successful, 0 failed, 200 monitored predictions, 0 monitored errors, and last-100 cancellation flagged share `0.20`. Client-observed latency was P50 `4.741041 ms`, P95 `5.155542 ms`, and P99 `5.699812 ms`; internal prediction latency was P50 `3.972729 ms`, P95 `4.283526 ms`, and P99 `4.717591 ms`. P99 is the latency below which 99% of these local benchmark requests completed; it highlights slow-tail behavior that an average can conceal. These are not production-traffic measurements.

## 5. Drift monitoring

`mlops/drift.py` monitors `items`, `order_value_inr`, `distance_km`, `prep_time_min`, `rider_load`, and `promo_used` with KS and PSI. It drops duplicate quantile edges, smooths empty proportions with `1e-4`, and reports effective bin counts. Weather PSI uses `clear`, `rain`, `heavy_rain`, and `missing`.

Train versus original test produced No drift for all numeric features and weather. PSI values were: items `0.000744` (6 bins), order value `0.001676` (10), distance `0.003085` (10), prep time `0.002971` (10), rider load `0.000899` (5), promo `0.000000` (1), and weather `0.000682`.

The deterministic shifted comparison adds 4 km and sets heavy rain to 25% with seed 42. It produced distance PSI `4.894525` and weather PSI `0.232559`, both Significant drift; other numeric features remained No drift. `promo_used` is monitored even though it is excluded from the final model feature register; its effective one-bin PSI is zero in this data.

Operational response is a recommendation, not automated workflow: PSI `<0.10` means routine monitoring; `0.10–0.20` means investigation and increased monitoring; `>0.20` means urgent significant-drift investigation. A PSI alert does not automatically retrain. Retraining should require cause investigation, sufficient newly labeled outcomes, time-relevant performance degradation, comparison with the current model and release gates, and approval.

## 6. Responsible AI

At cancellation threshold `0.10`, city diagnostics were:

| City | Orders | Actual cancellations | Selection rate | TPR | FPR | Precision |
|---|---:|---:|---:|---:|---:|---:|
| Bengaluru | 518 | 33 | 0.171815 | 0.363636 | 0.158763 | 0.134831 |
| Delhi | 450 | 25 | 0.153333 | 0.600000 | 0.127059 | 0.217391 |
| Hyderabad | 426 | 29 | 0.152582 | 0.551724 | 0.123426 | 0.246154 |
| Mumbai | 525 | 29 | 0.245714 | 0.724138 | 0.217742 | 0.162791 |
| Pune | 473 | 41 | 0.167019 | 0.463415 | 0.138889 | 0.240506 |

Demographic-parity difference was `0.093132`, equal-opportunity difference `0.360502`, and selection ratio `0.620974`, below the `0.80` review threshold. City is a geographic operational segment/proxy, not a protected demographic attribute; small positive counts make TPR and precision uncertain. A practical mitigation is targeted review or calibration by city/risk band, trading support capacity and possible delay for disparity investigation.

Proposed oversight bands are below `0.10` no action, `0.10–<0.20` proactive confirmation, and `>=0.20` human support call. Held-out counts were 1,961, 305, and 126 orders respectively, with expected orders per 1,000 of 819.816, 127.508, and 52.676. Model classification costs using ₹120 per false negative and ₹15 per false positive were ₹8,880, ₹3,915, and ₹1,305, totaling ₹14,100. These are not measured intervention costs; human review is a safeguard, not automatic cancellation or denial.

The complete generated-file privacy inventory, pseudonymization/anonymization definitions, model cards, and decision/risk records are in `docs/decisions.md`, `docs/model_card_eta.md`, and `docs/model_card_cancel_risk.md`. Support requests depend on local retrieval/model resources and may return HTTP 503 when allowed-request resources are unavailable; injection refusal is handled before retrieval.
