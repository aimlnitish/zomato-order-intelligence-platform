"""Part B Stage 1 Tasks 7-8: final ETA model, residuals, and artifact verification."""

from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import FunctionTransformer, Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features import build_features  # noqa: E402


SEED = 42
TARGET = "delivery_time_min"
LOG_COLUMNS = [
    "run_id",
    "model",
    "data_version",
    "params_json",
    "cv_rmse_mean",
    "cv_rmse_std",
    "val_rmse",
    "test_rmse",
    "test_mae",
    "test_r2",
    "notes",
]
NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "promo_used",
    "rating",
    "avg_prep_min",
    "price_tier",
    "order_hour",
    "is_peak_hour",
    "hour_sin",
    "hour_cos",
    "restaurant_frequency",
    "distance_rain_interaction",
]
CATEGORICAL_FEATURES = [
    "city",
    "weather",
    "payment_mode",
    "cuisine",
    "distance_band",
]
CANONICAL_LOG = ROOT / "experiments" / "experiment_log.csv"
LEGACY_LOG = ROOT / "reports" / "eta_experiment_log.csv"
ARTIFACT = ROOT / "models" / "eta_pipeline.joblib"
REPORT = ROOT / "reports" / "partB_eta_model.md"
B3_MARKER = "## B3 final model selection"


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _json_text(value: dict[str, Any]) -> str:
    return json.dumps(_jsonable(value), sort_keys=True)


def _preprocessor() -> ColumnTransformer:
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("num", numeric, NUMERIC_FEATURES),
            ("cat", categorical, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def _pipeline(freq_counts: dict[int, int], params: dict[str, Any]) -> Pipeline:
    estimator = XGBRegressor(
        **params,
        objective="reg:squarederror",
        eval_metric="rmse",
        tree_method="hist",
        n_jobs=1,
        random_state=SEED,
    )
    return Pipeline(
        [
            (
                "feature_builder",
                FunctionTransformer(
                    build_features,
                    kw_args={"freq_counts": freq_counts},
                    validate=False,
                ),
            ),
            ("preprocess", _preprocessor()),
            ("model", estimator),
        ]
    )


def _rmse(actual: pd.Series, predicted: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(actual, predicted)))


def _residual_std(residuals: np.ndarray) -> float:
    return float(np.std(residuals, ddof=1))


def _fmt(value: float) -> str:
    return f"{value:.6f}"


def _load_log() -> pd.DataFrame:
    if not CANONICAL_LOG.exists():
        raise RuntimeError(
            f"Missing canonical experiment log: {CANONICAL_LOG}. "
            "Migrate the existing 31-row log before running B3."
        )
    if LEGACY_LOG.exists():
        raise RuntimeError(
            f"Legacy experiment log still exists: {LEGACY_LOG}. "
            "Refusing to continue with competing logs."
        )
    log = pd.read_csv(CANONICAL_LOG, dtype=str, keep_default_na=False)
    if list(log.columns) != LOG_COLUMNS:
        raise RuntimeError("Experiment log schema does not match the required columns.")
    if len(log) != 31:
        raise RuntimeError(f"Expected exactly 31 exploratory rows before B3; found {len(log)}.")
    if log["run_id"].duplicated().any() or log["run_id"].eq("FINAL").any():
        raise RuntimeError("Experiment log already contains duplicate IDs or a FINAL row.")
    for value in log["params_json"]:
        json.loads(value)
    if log[["test_rmse", "test_mae", "test_r2"]].ne("").any().any():
        raise RuntimeError("Existing exploratory rows contain nonblank test metrics.")
    if log["val_rmse"].eq("").any():
        raise RuntimeError("Existing exploratory rows must have validation RMSE values.")
    return log


def _select_candidate(log: pd.DataFrame) -> tuple[pd.Series, dict[str, Any]]:
    candidates = log[log["model"].eq("RandomizedSearchCV-XGBRegressor")].copy()
    if len(candidates) != 20:
        raise RuntimeError(f"Expected 20 randomized-search rows; found {len(candidates)}.")
    candidates["cv_numeric"] = candidates["cv_rmse_mean"].astype(float)
    selected = candidates.sort_values("cv_numeric", kind="stable").iloc[0]
    params = json.loads(selected["params_json"])
    required = {
        "colsample_bytree",
        "learning_rate",
        "max_depth",
        "min_child_weight",
        "n_estimators",
        "subsample",
    }
    if set(params) != required:
        raise RuntimeError(f"Unexpected selected parameter keys: {sorted(params)}")
    return selected, params


def _markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    lines.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)
    return "\n".join(lines)


def _segment_rows(
    frame: pd.DataFrame,
    residuals: np.ndarray,
    groups: pd.Series,
) -> list[list[Any]]:
    rows: list[list[Any]] = []
    for group in ["short", "medium", "long", "distance missing"]:
        mask = groups.eq(group).to_numpy()
        values = residuals[mask]
        if len(values) == 0:
            rows.append([group, 0, "NA", "NA"])
        else:
            rows.append(
                [
                    group,
                    int(len(values)),
                    _fmt(float(np.sqrt(np.mean(values**2)))),
                    _fmt(_residual_std(values)),
                ]
            )
    return rows


def _render_b3_report(
    *,
    selected: pd.Series,
    params: dict[str, Any],
    validation_rmse: float,
    test_metrics: dict[str, float],
    residual_mean: float,
    residual_std: float,
    city_rows: list[list[Any]],
    distance_rows: list[list[Any]],
    artifact_bytes: int,
    artifact_mb: float,
    artifact_hash: str,
    five_predictions: list[float],
    baseline_test_rmse: float,
) -> str:
    criterion = baseline_test_rmse * 0.70
    criterion_status = "met" if test_metrics["rmse"] <= criterion else "not met"
    return f"""
{B3_MARKER}

The final candidate was selected using CV RMSE only from the existing B2 randomized-search
rows. The selected model is the CV-best XGBoost configuration, not the configuration with the
lowest validation RMSE. Its recorded CV RMSE was **{selected['cv_rmse_mean']}** and its recorded
shared-split validation RMSE was **{selected['val_rmse']}** minutes. The selected parameters were
`{_json_text(params)}`. The validation fit was independently reproduced at **{_fmt(validation_rmse)}**
minutes before refitting on all training rows. No test result was used for model selection.

## B3 test-set residual analysis

The complete final pipeline was refit on all 9,568 training rows, serialized, and verified before
the held-out test data was read. The test set was read once and one prediction array was reused for
all metrics and segment analyses. Residuals are defined as actual delivery time minus predicted
delivery time.

| Metric | Value |
| --- | ---: |
| Residual mean (minutes) | {_fmt(residual_mean)} |
| Residual standard deviation (minutes) | {_fmt(residual_std)} |
| Test RMSE (minutes) | {_fmt(test_metrics['rmse'])} |
| Test MAE (minutes) | {_fmt(test_metrics['mae'])} |
| Test R² | {_fmt(test_metrics['r2'])} |

## RMSE by city

{_markdown_table(['City', 'Rows', 'RMSE (minutes)'], city_rows)}

## RMSE by distance band, including missing distance

The analysis bands are short (`distance_km <= 2`), medium (`2 < distance_km <= 5`),
and long (`distance_km > 5`). The long band combines the feature builder's existing `far` and
`very_far` categories; the model feature builder was not changed. Missing distances are retained
as a separate group.

{_markdown_table(['Distance group', 'Rows', 'RMSE (minutes)', 'Residual std (minutes)'], distance_rows)}

The measured distance-group results above are used to state whether error spread widens with
distance. A typical ETA error is approximately **{_fmt(test_metrics['rmse'])} minutes** by the RMSE
measure. Limitations include reliance on static restaurant metadata and the possibility that the
least reliable segment is represented by relatively few orders, especially the missing-distance
group.

## B3 final test metrics and 30% improvement criterion

The documented baseline test RMSE is **{_fmt(baseline_test_rmse)}** minutes. The required threshold
is **{_fmt(criterion)}** minutes (`baseline_test_RMSE * 0.70`). The final test RMSE is
**{_fmt(test_metrics['rmse'])}** minutes, so the 30% improvement criterion is **{criterion_status}**.

## Final artifact details

The complete pipeline is saved at `models/eta_pipeline.joblib` with `build_features` as its first
step, the preprocessing transformer, and the final estimator. It contains the full-training
restaurant frequency dictionary in the feature transformer's `kw_args`.

| Artifact property | Value |
| --- | --- |
| Path | `models/eta_pipeline.joblib` |
| Size (bytes) | {artifact_bytes} |
| Size (MB, decimal) | {artifact_mb:.6f} |
| SHA-256 | `{artifact_hash}` |
| Under 25 MiB | **{artifact_bytes < 25 * 1024 * 1024}** |

The project must be deployed with `data/restaurants.csv` and the importable `src.features` module.
Joblib/pickle artifacts must never be loaded from untrusted sources.

## Five-row reload verification

The saved artifact was loaded without refitting. Its first step was verified as
`feature_builder`, and it produced five finite predictions from the already-loaded test dataframe:

`{', '.join(f'{value:.6f}' for value in five_predictions)}`

## Experiment log and reproducibility

The canonical experiment log is `experiments/experiment_log.csv`. The existing 31 exploratory rows
were preserved with blank test metrics, and exactly one `FINAL` row was appended. The final row
retains the selected CV RMSE, the shared-split validation RMSE from before full-training refit,
and the one-time final test metrics. Reproduce B3 from the repository root with:

`PYTHONPATH=. python scripts/partB_eta_final_model.py`
""".strip()


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)

    if ARTIFACT.exists():
        raise RuntimeError(f"Refusing to overwrite existing final artifact: {ARTIFACT}")
    existing_report = REPORT.read_text(encoding="utf-8")
    if B3_MARKER in existing_report:
        raise RuntimeError("B3 report section already exists; refusing to duplicate final results.")

    log = _load_log()
    train = pd.read_csv(ROOT / "data" / "train.csv")
    if len(train) != 9568:
        raise RuntimeError(f"Expected 9,568 training rows; found {len(train)}.")
    data_hash = hashlib.sha256((ROOT / "data" / "train.csv").read_bytes()).hexdigest()
    if log["data_version"].ne(data_hash).any():
        raise RuntimeError("Existing experiment-log data_version does not match data/train.csv.")

    selected, params = _select_candidate(log)
    x = train.drop(columns=[TARGET])
    y = train[TARGET]
    train_fit, train_val = train_test_split(train, test_size=0.2, random_state=42)
    x_fit = train_fit.drop(columns=[TARGET]).reset_index(drop=True)
    x_val = train_val.drop(columns=[TARGET]).reset_index(drop=True)
    y_fit = train_fit[TARGET].reset_index(drop=True)
    y_val = train_val[TARGET].reset_index(drop=True)
    if (len(x_fit), len(x_val)) != (7654, 1914):
        raise RuntimeError(f"Unexpected ETA split sizes: {len(x_fit)}/{len(x_val)}")

    split_counts = x_fit["restaurant_id"].value_counts().to_dict()
    validation_pipeline = _pipeline(split_counts, params)
    validation_pipeline.fit(x_fit, y_fit)
    validation_predictions = validation_pipeline.predict(x_val)
    validation_rmse = _rmse(y_val, validation_predictions)
    recorded_validation_rmse = float(selected["val_rmse"])
    if not np.isclose(validation_rmse, recorded_validation_rmse, atol=1e-5):
        raise RuntimeError(
            f"Reproduced validation RMSE {validation_rmse:.8f} differs from log "
            f"value {recorded_validation_rmse:.8f}."
        )

    full_counts = x["restaurant_id"].value_counts().to_dict()
    final_pipeline = _pipeline(full_counts, params)
    final_pipeline.fit(x, y)
    ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipeline, ARTIFACT, compress=3)
    artifact_bytes = ARTIFACT.stat().st_size
    if artifact_bytes >= 25 * 1024 * 1024:
        raise RuntimeError(f"Final artifact exceeds 25 MiB: {artifact_bytes} bytes")
    artifact_hash = hashlib.sha256(ARTIFACT.read_bytes()).hexdigest()
    loaded_pipeline = joblib.load(ARTIFACT)
    if not isinstance(loaded_pipeline, Pipeline):
        raise RuntimeError("Reloaded artifact is not an sklearn Pipeline.")
    if loaded_pipeline.steps[0][0] != "feature_builder":
        raise RuntimeError("Reloaded pipeline does not start with feature_builder.")
    feature_step = loaded_pipeline.named_steps["feature_builder"]
    if not isinstance(feature_step, FunctionTransformer) or feature_step.func is not build_features:
        raise RuntimeError("Reloaded feature_builder is not the shared build_features transformer.")
    if feature_step.kw_args.get("freq_counts") != full_counts:
        raise RuntimeError("Reloaded pipeline does not contain the full-training frequency counts.")

    # This is the only test-set read in B3, and it occurs after final fit and artifact verification.
    test = pd.read_csv(ROOT / "data" / "test.csv")
    x_test = test.drop(columns=[TARGET])
    y_test = test[TARGET]
    test_predictions = np.asarray(loaded_pipeline.predict(x_test), dtype=float)
    if len(test_predictions) != len(test) or not np.isfinite(test_predictions).all():
        raise RuntimeError("Final test predictions are not finite or have the wrong length.")
    residuals = y_test.to_numpy(dtype=float) - test_predictions
    test_metrics = {
        "rmse": _rmse(y_test, test_predictions),
        "mae": float(mean_absolute_error(y_test, test_predictions)),
        "r2": float(r2_score(y_test, test_predictions)),
    }

    city_rows = []
    for city, group in test.groupby("city", dropna=False, sort=True):
        mask = test["city"].eq(city).to_numpy()
        city_rows.append([str(city), int(mask.sum()), _fmt(float(np.sqrt(np.mean(residuals[mask] ** 2))))])
    distance = test["distance_km"]
    groups = pd.Series(
        np.select(
            [distance.isna(), distance.le(2), distance.le(5)],
            ["distance missing", "short", "medium"],
            default="long",
        ),
        index=test.index,
    )
    distance_rows = _segment_rows(test, residuals, groups)

    final_row = {
        "run_id": "FINAL",
        "model": "XGBRegressor",
        "data_version": data_hash,
        "params_json": _json_text(params),
        "cv_rmse_mean": selected["cv_rmse_mean"],
        "cv_rmse_std": selected["cv_rmse_std"],
        "val_rmse": selected["val_rmse"],
        "test_rmse": _fmt(test_metrics["rmse"]),
        "test_mae": _fmt(test_metrics["mae"]),
        "test_r2": _fmt(test_metrics["r2"]),
        "notes": "CV-selected B2 configuration; one-time test evaluation after full-training refit.",
    }
    final_log = pd.concat([log, pd.DataFrame([final_row], columns=LOG_COLUMNS)], ignore_index=True)
    if len(final_log) != 32 or final_log["run_id"].duplicated().any():
        raise RuntimeError("Final experiment log integrity check failed.")
    if final_log["run_id"].eq("FINAL").sum() != 1:
        raise RuntimeError("Experiment log must contain exactly one FINAL row.")
    if final_log.iloc[:-1][["test_rmse", "test_mae", "test_r2"]].ne("").any().any():
        raise RuntimeError("Exploratory rows acquired test metrics.")
    final_log.to_csv(CANONICAL_LOG, index=False)

    five_predictions = test_predictions[:5]
    if len(five_predictions) != 5 or not np.isfinite(five_predictions).all():
        raise RuntimeError("Five-row reload verification failed.")
    report_section = _render_b3_report(
        selected=selected,
        params=params,
        validation_rmse=validation_rmse,
        test_metrics=test_metrics,
        residual_mean=float(np.mean(residuals)),
        residual_std=_residual_std(residuals),
        city_rows=city_rows,
        distance_rows=distance_rows,
        artifact_bytes=artifact_bytes,
        artifact_mb=artifact_bytes / 1_000_000,
        artifact_hash=artifact_hash,
        five_predictions=[float(value) for value in five_predictions],
        baseline_test_rmse=_rmse(y_test, np.full(len(y_test), float(y.mean()))),
    )
    REPORT.write_text(existing_report.rstrip() + "\n\n" + report_section + "\n", encoding="utf-8")

    print(f"Selected model: XGBRegressor with CV RMSE {selected['cv_rmse_mean']}")
    print(f"Validation RMSE: {validation_rmse:.6f}")
    print(f"Test RMSE / MAE / R2: {test_metrics['rmse']:.6f} / {test_metrics['mae']:.6f} / {test_metrics['r2']:.6f}")
    print(f"Artifact: {ARTIFACT.relative_to(ROOT)} | bytes={artifact_bytes} | sha256={artifact_hash}")
    print("Five reloaded predictions: " + ", ".join(f"{value:.6f}" for value in five_predictions))
    print(f"Wrote {CANONICAL_LOG.relative_to(ROOT)} with {len(final_log)} rows")
    print(f"Wrote {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
