# Zomato Order Intelligence Platform

## Environment Setup

This project uses Python 3.12 in the project-local `.venv` on macOS ARM64.

```bash
source .venv/bin/activate
python --version
pip install -r requirements-dev.txt
```

XGBoost requires the macOS OpenMP runtime. Install it once with Homebrew:

```bash
brew install libomp
```

The approved environment uses CPU-first execution. Optional NLP dependencies are intentionally excluded from the initial environment and are not required for the baseline setup.
