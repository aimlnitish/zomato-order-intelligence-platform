# Testing Strategy

## General rules
- Tests are executable from repository root.
- Fix all random seeds to 42 except generator seed 2026.
- Assertions must fail loudly with useful messages.
- Every report metric must be emitted by code.
- Never use test set to tune/select models or thresholds.
- Record commands, exit codes and concise outputs in `docs/verification_log.md`.

## Test layers
1. **Data contract tests:** file existence, schemas, row counts, types, ranges, duplicate checks, null counts.
2. **Transformation tests:** explicit timestamp parsing, city normalization, INR parsing, feature generation, unknown category handling.
3. **Leakage tests:** split-before-statistics; train-only fit of imputers/scalers/encoders/frequency counts; OOF-only cancellation threshold.
4. **Numerical equivalence:** NumPy/Pandas within 1e-6; manual precision/recall/F1; Gini within 1e-9; SHAP additivity within 1e-4; neural parameter counts; checkpoint logits within 1e-6.
5. **Model acceptance:** ETA >=30% baseline RMSE improvement; cancellation PR-AUC >=2x positive rate release gate; positive ETA outputs; no NaN probabilities; artefact size <25MB.
6. **RAG tests:** 18 docs indexed, cosine config, unit embeddings, metadata filtering, four retrievers measured on 16 golden questions, OOS threshold sweep.
7. **Guardrail tests:** 10 attacks + 10 benign; harmful content policy; 8 output masking/link tests.
8. **API tests:** valid endpoints 200; invalid request 422; offline/API equality within 1e-9 on five test examples; injection refused.
9. **MLOps tests:** release gates pass and deliberate fail; 200 simulated requests; JSONL excludes raw request/personal data; P50/P95/P99.
10. **Drift/fairness tests:** unshifted and shifted comparisons; expected distance PSI behavior; five-city fairness measures; privacy inventory complete.
11. **Reproduction test:** fresh clone, install requirements, run README commands in order, verify all reports/models/logs.

## Part-specific acceptance
Use `MASTER_REQUIREMENTS.md` as the exhaustive criterion list. Do not duplicate or weaken its requirements here.

## Evidence standard
- `VERIFIED` means command ran and passed.
- Code review alone is `REVIEW`, not `VERIFIED`.
- If Docker cannot run, record the assignment-approved local Uvicorn alternative and evidence.
- If local LLM cannot run, document deterministic stub choice and verify same function interface.
- Store only sanitized sample prediction logs in the verification log.
