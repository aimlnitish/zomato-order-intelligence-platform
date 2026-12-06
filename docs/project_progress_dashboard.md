# Zomato Order Intelligence Platform
## Capstone Project Progress Dashboard

**Snapshot:** 6 December 2026
**Repository:** `aimlnitish/zomato-order-intelligence-platform`  
**Branch:** `main`  
**Official deadline:** 20 December 2026, 11:59 PM IST

This dashboard records implementation evidence, not a fabricated completion percentage.

## Daily progress — 6 December 2026

Part D Tasks 1–6 are complete and verified. Task 6 results: human-vs-judge MAE `0.75`, within-one-point share `75% (6/8)`, and full test suite `47 passed`. Next milestone: Part E requirements analysis.

## Status at a glance

| Workstream | Status | Evidence |
|---|---|---|
| Requirements, architecture, environment and generator | 🟢 Complete | Planning documents, pinned requirements, generated data |
| Part A — Tasks A1–A2 | 🟢 Complete | `scripts/partA_clean_and_audit.py`, `scripts/partA_analysis.py`, `reports/partA_data_audit.md` |
| Part B Stage 1 — ETA Tasks 1–8 | 🟢 Complete | ETA scripts, `reports/partB_eta_model.md`, `models/eta_pipeline.joblib` |
| Part B Stage 2 — cancellation Tasks 9–16 | 🟢 Complete | Cancellation scripts, `reports/partB_cancel_risk.md`, pipeline and threshold artifacts |
| Part B Stage 3 — neural challenger Tasks 17–21 | 🟢 Complete | `scripts/partB_neural_challenger.py`, `reports/partB_neural_challenger.md`, `models/cancel_mlp.pt` |
| Part C — customer intelligence | 🟢 Complete | `scripts/partC_customer_intelligence.py`, `reports/partC_customer_intelligence.md`, 13 passing automated tests |
| Part D Tasks 1–4 — triage, index, retrieval, grounded answers | 🟢 Complete | `reports/partD_support_assistant.md`, Part D scripts, 22 focused Part D tests |
| Part D Tasks 5–6 — guards and judge evaluation | 🟢 Complete | `app/guardrails.py`, `prompts/judge_rubric.txt`, `scripts/partD_judge_evaluation.py`, `data/partD_human_grades.json`, `reports/partD_support_assistant.md`; MAE `0.75`, within-one-point share `75% (6/8)`, 47 passing tests |
| Part E — API, MLOps and responsible AI | ⚪ Pending | Not started |
| Fresh-clone reproduction and final submission audit | ⚪ Pending | Not started |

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

## Current repository scope

The completed system covers the offline Part A/Part B/Part C modelling workflow and Part D Tasks 1–6 (ticket triage, persisted help-center RAG index, retrieval comparisons, grounded-answer similarity guardrail, input/output/harmful-content guardrails, and five-dimension judge evaluation with human alignment: MAE `0.75`, within-one-point share `75% (6/8)`, full test suite `47 passed`). Part E (starting with Part E requirements analysis) remains pending.

## Planned remaining sequence

1. Part E requirements analysis (API contract, Docker, release gates, monitoring, drift, fairness, privacy, and model cards).
2. Part E API, Docker, release gates, monitoring, drift, fairness, privacy, and model cards.
3. Fresh-clone reproduction, Git audit, and submission.

The assignment requirement of at least 12 meaningful commits across at least 8 calendar days remains visible in the planning documents and is not claimed complete here.
