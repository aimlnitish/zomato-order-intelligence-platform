# Zomato Order Intelligence Platform
## Capstone Project Progress Dashboard

**Snapshot:** 3 December 2026  
**Repository:** `aimlnitish/zomato-order-intelligence-platform`  
**Branch:** `main`  
**Official deadline:** 20 December 2026, 11:59 PM IST

This dashboard records implementation evidence, not a fabricated completion percentage.

## Status at a glance

| Workstream | Status | Evidence |
|---|---|---|
| Requirements, architecture, environment and generator | 🟢 Complete | Planning documents, pinned requirements, generated data |
| Part A — Tasks A1–A2 | 🟢 Complete | `scripts/partA_clean_and_audit.py`, `scripts/partA_analysis.py`, `reports/partA_data_audit.md` |
| Part B Stage 1 — ETA Tasks 1–8 | 🟢 Complete | ETA scripts, `reports/partB_eta_model.md`, `models/eta_pipeline.joblib` |
| Part B Stage 2 — cancellation Tasks 9–16 | 🟢 Complete | Cancellation scripts, `reports/partB_cancel_risk.md`, pipeline and threshold artifacts |
| Part B Stage 3 — neural challenger | ⚪ Pending | No neural challenger implementation yet |
| Part C — customer intelligence | ⚪ Pending | Not started |
| Part D — support assistant and RAG | ⚪ Pending | Not started |
| Part E — API, MLOps and responsible AI | ⚪ Pending | Not started |
| Fresh-clone reproduction and final submission audit | ⚪ Pending | Not started |

## Completed Part B evidence

- ETA: `models/eta_pipeline.joblib` and `reports/partB_eta_model.md`.
- Cancellation comparison: `reports/cancel_cv_fold_results.csv` and the Task 12–13 sections of `reports/partB_cancel_risk.md`.
- Cancellation threshold: `reports/cancel_threshold_sweep.csv` and `models/cancel_threshold.json` with application threshold `0.10`.
- Cancellation explainability: Task 15 SHAP evidence in `reports/partB_cancel_risk.md`.
- Final cancellation pipeline: `models/cancel_pipeline.joblib`, with `build_features` as its first step.

## Current repository scope

The completed system is an offline Part A/Part B modelling workflow. No API, support assistant, RAG index, customer intelligence module, anomaly detector, recommender, neural challenger, MLOps, fairness, or deployment implementation is complete.

## Planned remaining sequence

1. Part B Stage 3 neural challenger.
2. Part C customer segmentation, anomaly detection, and recommender.
3. Part D triage, retrieval, RAG, guardrails, and evaluation.
4. Part E API, Docker, release gates, monitoring, drift, fairness, privacy, and model cards.
5. Fresh-clone reproduction, Git audit, and submission.

The assignment requirement of at least 12 meaningful commits across at least 8 calendar days remains visible in the planning documents and is not claimed complete here.
