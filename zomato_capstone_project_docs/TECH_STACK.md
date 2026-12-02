# Technology Stack and Resource Policy

## Hardware profile
Apple M5 Pro Mac mini, 32+ GB RAM, VS Code. Apple Silicon ARM64 environment.

## Selected stack
| Area | Choice | Policy |
|---|---|---|
| Runtime | Python 3.12 (candidate) | Confirm package wheels before pinning |
| Environment | `venv` + `pip` | One isolated project environment |
| Data | NumPy, pandas, SciPy | Pin tested versions |
| Classical ML | scikit-learn | Pipelines and CV |
| Imbalance | imbalanced-learn | Sampler inside CV training folds |
| Boosting | XGBoost | CPU mode initially |
| Explainability | SHAP | TreeExplainer for required tree model |
| Neural | PyTorch CPU | Assignment only requires CPU |
| NLP | Transformers | Optional local Qwen 2.5 0.5B |
| Embeddings | sentence-transformers | Small local embedding model |
| Vector DB | ChromaDB | Local persistent collection |
| Keyword search | rank-bm25 or own BM25 | Regex tokenization required |
| API | FastAPI, Uvicorn, Pydantic | Single app |
| Tests | Plain assert scripts + TestClient | Match rubric |
| Persistence | joblib, torch state_dict | Never load untrusted artefacts |
| Packaging | Docker | CPU-only PyTorch wheels |
| VCS | Git/GitHub | One final branch `main` |

## Install and resource policy
- Use a project-local `.venv`; do not modify global Python.
- Prefer Python 3.12 only if all selected wheels are available for macOS ARM64. If a required package has a compatibility issue, use Python 3.11 rather than forcing a fragile install.
- Pin exact versions in `requirements.txt` after a clean environment installation and smoke test.
- CPU is sufficient per assignment. Do not enable GPU/MPS merely because hardware supports acceleration.
- Avoid nested parallelism: use modest `n_jobs` for searches/forests and run expensive phases sequentially.
- Do not train multiple large models simultaneously.
- Bound random forest size/depth/leaf size and use joblib compression to satisfy <25 MB.
- Save intermediate outputs; do not rerun expensive stages unnecessarily.
- Keep Chroma and prediction logs out of Git; provide deterministic rebuild scripts.
- Docker must install CPU PyTorch wheels to avoid CUDA packages and multi-GB image bloat.

## Local LLM decision
**Default:** deterministic stub with same callable interface and all required evaluation/reporting.  
**Optional upgrade:** Qwen 2.5 0.5B local, greedy decoding, only if model download, memory and runtime are acceptable. Keep this optional so the core capstone remains reproducible and does not depend on a paid API.

## Embedding decision
Start with a compact sentence-transformer and local cache. Verify embedding dimensions and unit norms. If model availability/runtime is a blocker, use assignment-permitted TF-IDF dense retrieval; document the exact free path chosen.

## No-go list
No paid LLM API, hosted vector DB, cloud deployment, tracking SaaS, microservices, notebooks, plot files, unnecessary agent frameworks or unneeded dependencies.
