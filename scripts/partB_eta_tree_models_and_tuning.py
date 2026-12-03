"""Part B Stage 1 Tasks 5-6: tree models, tuning, and ETA experiment log."""

from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    RandomizedSearchCV,
    cross_validate,
    train_test_split,
)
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


def _cv() -> KFold:
    return KFold(n_splits=5, shuffle=True, random_state=SEED)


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


def _feature_builder(freq_counts: dict[int, int]) -> FunctionTransformer:
    return FunctionTransformer(
        build_features,
        kw_args={"freq_counts": freq_counts},
        validate=False,
    )


def _pipeline(freq_counts: dict[int, int], estimator: Any) -> Pipeline:
    return Pipeline(
        [
            ("feature_builder", _feature_builder(freq_counts)),
            ("preprocess", _preprocessor()),
            ("model", estimator),
        ]
    )


def _transformer_pipeline(freq_counts: dict[int, int]) -> Pipeline:
    return Pipeline(
        [
            ("feature_builder", _feature_builder(freq_counts)),
            ("preprocess", _preprocessor()),
        ]
    )


def _rmse(y_true: pd.Series, predictions: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, predictions)))


def _cv_summary(estimator: Any, x: pd.DataFrame, y: pd.Series) -> tuple[float, float]:
    scores = cross_validate(
        estimator,
        x,
        y,
        cv=_cv(),
        scoring="neg_root_mean_squared_error",
        n_jobs=1,
        return_train_score=False,
    )["test_score"]
    rmse = -scores
    return float(rmse.mean()), float(rmse.std())


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _params_json(params: dict[str, Any]) -> str:
    return json.dumps(_jsonable(params), sort_keys=True)


def _metric(value: float) -> str:
    return f"{value:.6f}"


def _log_row(
    *,
    run_id: str,
    model: str,
    data_version: str,
    params: dict[str, Any],
    cv_mean: float,
    cv_std: float,
    val_rmse: float,
    notes: str,
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "model": model,
        "data_version": data_version,
        "params_json": _params_json(params),
        "cv_rmse_mean": _metric(cv_mean),
        "cv_rmse_std": _metric(cv_std),
        "val_rmse": _metric(val_rmse),
        "test_rmse": "",
        "test_mae": "",
        "test_r2": "",
        "notes": notes,
    }


def _evaluate_pipeline(
    pipeline: Pipeline,
    x_fit: pd.DataFrame,
    y_fit: pd.Series,
    x_val: pd.DataFrame,
    y_val: pd.Series,
) -> tuple[float, float, np.ndarray]:
    pipeline.fit(x_fit, y_fit)
    predictions = pipeline.predict(x_val)
    return _rmse(y_val, predictions), r2_score(y_val, predictions), predictions


def _rf_importance_rows(
    pipeline: Pipeline,
    x_val: pd.DataFrame,
    y_val: pd.Series,
) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
    names = pipeline.named_steps["preprocess"].get_feature_names_out()
    forest = pipeline.named_steps["model"]
    transformed_val = pipeline.named_steps["preprocess"].transform(
        pipeline.named_steps["feature_builder"].transform(x_val)
    )
    impurity = sorted(
        zip(names, forest.feature_importances_), key=lambda item: item[1], reverse=True
    )[:5]
    permutation = permutation_importance(
        forest,
        transformed_val,
        y_val,
        scoring="neg_root_mean_squared_error",
        n_repeats=10,
        random_state=SEED,
        n_jobs=1,
    )
    permutation_rows = sorted(
        zip(names, permutation.importances_mean), key=lambda item: item[1], reverse=True
    )[:5]
    return [(str(name), float(value)) for name, value in impurity], [
        (str(name), float(value)) for name, value in permutation_rows
    ]


def _xgb_direct(
    transformer: Pipeline,
    x_fit: pd.DataFrame,
    y_fit: pd.Series,
    x_val: pd.DataFrame,
    y_val: pd.Series,
) -> tuple[XGBRegressor, float, float, float]:
    x_fit_transformed = transformer.fit_transform(x_fit, y_fit)
    x_val_transformed = transformer.transform(x_val)
    model = XGBRegressor(
        n_estimators=500,
        max_depth=4,
        learning_rate=0.05,
        min_child_weight=1,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="reg:squarederror",
        eval_metric="rmse",
        tree_method="hist",
        n_jobs=1,
        random_state=SEED,
        early_stopping_rounds=30,
    )
    model.fit(
        x_fit_transformed,
        y_fit,
        eval_set=[(x_val_transformed, y_val)],
        verbose=False,
    )
    predictions = model.predict(x_val_transformed)
    return model, _rmse(y_val, predictions), r2_score(y_val, predictions), float(
        model.best_iteration
    )


def _search_row_params(cv_row: pd.Series, prefix: str = "param_") -> dict[str, Any]:
    return {
        str(key)[len(prefix) :].replace("model__", ""): _jsonable(value)
        for key, value in cv_row.items()
        if str(key).startswith(prefix)
    }


def _render_task56(
    *,
    split_sizes: tuple[int, int],
    rf_params: dict[str, Any],
    rf_oob_r2: float,
    rf_val_r2: float,
    rf_val_rmse: float,
    rf_impurity: list[tuple[str, float]],
    rf_permutation: list[tuple[str, float]],
    xgb_params: dict[str, Any],
    xgb_best_iteration: float,
    xgb_val_rmse: float,
    xgb_val_r2: float,
    grid_params: dict[str, Any],
    grid_best_cv_rmse: float,
    grid_best_val_rmse: float,
    random_params: dict[str, Any],
    random_best_cv_rmse: float,
    random_best_val_rmse: float,
    log_rows: int,
) -> str:
    def table(headers: list[str], rows: list[list[Any]]) -> str:
        lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
        lines.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)
        return "\n".join(lines)

    impurity_rows = [[name, _metric(value)] for name, value in rf_impurity]
    permutation_rows = [[name, _metric(value)] for name, value in rf_permutation]
    return f"""
## Validation split protocol

Tasks 5–6 use one ETA validation split created exactly as
`train_test_split(train, test_size=0.2, random_state=42)`. The split contains
**{split_sizes[0]}** model-training rows and **{split_sizes[1]}** held-out validation rows.
The same rows are reused for Random Forest validation, XGBoost early stopping and all
reported validation comparisons. The Part A test set is not used for tuning or model choice.

## Random Forest results

The Random Forest uses `n_estimators={rf_params['n_estimators']}`, `max_depth={rf_params['max_depth']}`,
`min_samples_leaf={rf_params['min_samples_leaf']}`, `max_features={rf_params['max_features']}`,
`random_state=42`, and `oob_score=True`. It was fit on the 80% split portion.

{table(['Metric', 'Value'], [['OOB R²', _metric(rf_oob_r2)], ['Validation R²', _metric(rf_val_r2)], ['Validation RMSE (minutes)', _metric(rf_val_rmse)]])}

### Top five impurity-based features

{table(['Feature', 'Importance'], impurity_rows)}

### Top five permutation-importance features

{table(['Feature', 'Mean decrease in validation score'], permutation_rows)}

Impurity importance measures total split-based impurity reduction and can favor continuous or
high-cardinality one-hot features. Permutation importance measures the validation-score change
when a feature is shuffled, so disagreement is expected when correlated features can substitute
for one another; rankings are therefore interpreted as complementary rather than causal effects.

## XGBoost results and early stopping

The direct XGBoost fit uses CPU histogram training, `n_estimators=500`, `max_depth=4`,
`learning_rate=0.05`, `min_child_weight=1`, `subsample=0.9`, `colsample_bytree=0.9`,
and early stopping after 30 rounds without validation-RMSE improvement. Early stopping is used
only for this direct fit, not in either search estimator.

{table(['Metric', 'Value'], [['Best iteration (0-based)', int(xgb_best_iteration)], ['Validation RMSE (minutes)', _metric(xgb_val_rmse)], ['Validation R²', _metric(xgb_val_r2)]])}

## GridSearchCV configuration and results

GridSearchCV searches the Random Forest family with 5-fold shuffled CV (`random_state=42`),
`scoring="neg_root_mean_squared_error"`, and no test data. Negative scores are converted to
positive RMSE for reporting. The best parameters were `{json.dumps(rf_params, sort_keys=True)}`;
the best CV RMSE was **{_metric(grid_best_cv_rmse)}** minutes and its validation RMSE on the
single held-out split was **{_metric(grid_best_val_rmse)}** minutes.

## RandomizedSearchCV configuration and results

RandomizedSearchCV searches a different model family, XGBoost, with 20 sampled configurations,
5-fold shuffled CV (`random_state=42`), `scoring="neg_root_mean_squared_error"`, CPU histogram
training, and no early-stopping parameters. The best parameters were
`{json.dumps(random_params, sort_keys=True)}`; the best CV RMSE was **{_metric(random_best_cv_rmse)}**
minutes and its validation RMSE was **{_metric(random_best_val_rmse)}** minutes.

## Experiment log summary

`experiments/experiment_log.csv` contains **{log_rows}** meaningful exploratory rows with the
required columns. Every row uses the SHA-256 of `data/train.csv` as `data_version`; all test
metric cells are blank, and no `FINAL` row is present. Validation RMSE values use the one
Task 5 split. Search selection uses CV RMSE from the training portion only.

## Comparison with B1 linear and regularized models

The existing B1 results remain unchanged. B1 linear regression reported 5-fold CV RMSE
**5.995034 ± 0.153917** minutes, while its KNN comparison selected `k=15` with CV RMSE
**7.642967** minutes. Ridge, Lasso and ElasticNet remain documented in the earlier B1 section;
the tree-model validation results above are held-out validation results from the shared 80/20
split and are not directly interchangeable with B1's cross-validation estimates. No test metric
was used to select any Task 5–6 model.
""".strip()


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)

    train = pd.read_csv(ROOT / "data" / "train.csv")
    data_version = hashlib.sha256((ROOT / "data" / "train.csv").read_bytes()).hexdigest()
    train_fit, train_val = train_test_split(train, test_size=0.2, random_state=42)
    x_fit = train_fit.drop(columns=[TARGET])
    x_val = train_val.drop(columns=[TARGET])
    y_fit = train_fit[TARGET]
    y_val = train_val[TARGET]
    x_fit = x_fit.reset_index(drop=True)
    x_val = x_val.reset_index(drop=True)
    y_fit = y_fit.reset_index(drop=True)
    y_val = y_val.reset_index(drop=True)
    assert len(x_fit) == int(len(train) * 0.8)
    assert len(x_fit) + len(x_val) == len(train)

    freq_counts = x_fit["restaurant_id"].value_counts().to_dict()
    log_rows: list[dict[str, Any]] = []

    dummy = DummyRegressor(strategy="mean")
    dummy_cv_mean, dummy_cv_std = _cv_summary(dummy, x_fit, y_fit)
    dummy.fit(x_fit, y_fit)
    dummy_val_rmse = _rmse(y_val, dummy.predict(x_val))
    log_rows.append(
        _log_row(
            run_id="TASK56_BASELINE",
            model="DummyRegressor",
            data_version=data_version,
            params={"strategy": "mean"},
            cv_mean=dummy_cv_mean,
            cv_std=dummy_cv_std,
            val_rmse=dummy_val_rmse,
            notes="Training-portion mean baseline; validation only; no test metrics.",
        )
    )

    rf_params = {
        "n_estimators": 300,
        "max_depth": None,
        "min_samples_leaf": 1,
        "max_features": 1.0,
        "oob_score": True,
        "random_state": SEED,
        "n_jobs": 1,
    }
    rf = RandomForestRegressor(**rf_params)
    rf_pipeline = _pipeline(freq_counts, rf)
    rf_cv_mean, rf_cv_std = _cv_summary(rf_pipeline, x_fit, y_fit)
    rf_val_rmse, rf_val_r2, _ = _evaluate_pipeline(rf_pipeline, x_fit, y_fit, x_val, y_val)
    rf_oob_r2 = float(rf_pipeline.named_steps["model"].oob_score_)
    rf_impurity, rf_permutation = _rf_importance_rows(rf_pipeline, x_val, y_val)
    log_rows.append(
        _log_row(
            run_id="TASK56_RF_DIRECT",
            model="RandomForestRegressor",
            data_version=data_version,
            params=rf_params,
            cv_mean=rf_cv_mean,
            cv_std=rf_cv_std,
            val_rmse=rf_val_rmse,
            notes="Direct RF fit on the 80% split portion with OOB scoring; no test metrics.",
        )
    )

    xgb_direct_params = {
        "n_estimators": 500,
        "max_depth": 4,
        "learning_rate": 0.05,
        "min_child_weight": 1,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "early_stopping_rounds": 30,
        "random_state": SEED,
        "tree_method": "hist",
    }
    xgb_transformer = _transformer_pipeline(freq_counts)
    xgb_direct, xgb_val_rmse, xgb_val_r2, xgb_best_iteration = _xgb_direct(
        xgb_transformer, x_fit, y_fit, x_val, y_val
    )
    xgb_cv_pipeline = _pipeline(
        freq_counts,
        XGBRegressor(
            n_estimators=500,
            max_depth=4,
            learning_rate=0.05,
            min_child_weight=1,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="reg:squarederror",
            eval_metric="rmse",
            tree_method="hist",
            n_jobs=1,
            random_state=SEED,
        ),
    )
    xgb_cv_mean, xgb_cv_std = _cv_summary(xgb_cv_pipeline, x_fit, y_fit)
    log_rows.append(
        _log_row(
            run_id="TASK56_XGB_DIRECT",
            model="XGBRegressor",
            data_version=data_version,
            params=xgb_direct_params,
            cv_mean=xgb_cv_mean,
            cv_std=xgb_cv_std,
            val_rmse=xgb_val_rmse,
            notes="Direct CPU XGBoost fit with validation early stopping; no test metrics.",
        )
    )

    grid = GridSearchCV(
        _pipeline(
            freq_counts,
            RandomForestRegressor(random_state=SEED, oob_score=False, n_jobs=1),
        ),
        param_grid={
            "model__n_estimators": [120, 240],
            "model__max_depth": [None, 12],
            "model__min_samples_leaf": [1, 3],
            "model__max_features": [1.0],
        },
        scoring="neg_root_mean_squared_error",
        cv=_cv(),
        n_jobs=1,
        refit=True,
        error_score="raise",
    )
    grid.fit(x_fit, y_fit)
    grid_best_val_rmse = _rmse(y_val, grid.best_estimator_.predict(x_val))
    grid_best_cv_rmse = float(-grid.best_score_)
    grid_best_params = {key.replace("model__", ""): value for key, value in grid.best_params_.items()}
    for index, cv_row in pd.DataFrame(grid.cv_results_).iterrows():
        params = _search_row_params(cv_row)
        candidate = _pipeline(
            freq_counts,
            RandomForestRegressor(
                **params,
                random_state=SEED,
                oob_score=False,
                n_jobs=1,
            ),
        )
        candidate_cv_mean = float(-cv_row["mean_test_score"])
        candidate_cv_std = float(cv_row["std_test_score"])
        candidate_val_rmse, _, _ = _evaluate_pipeline(candidate, x_fit, y_fit, x_val, y_val)
        log_rows.append(
            _log_row(
                run_id=f"TASK56_GRID_{index + 1:02d}",
                model="GridSearchCV-RandomForestRegressor",
                data_version=data_version,
                params=params,
                cv_mean=candidate_cv_mean,
                cv_std=candidate_cv_std,
                val_rmse=candidate_val_rmse,
                notes="Grid-search trial; CV and validation use training data only; test metrics blank.",
            )
        )

    random_search = RandomizedSearchCV(
        _pipeline(
            freq_counts,
            XGBRegressor(
                objective="reg:squarederror",
                eval_metric="rmse",
                tree_method="hist",
                n_jobs=1,
                random_state=SEED,
            ),
        ),
        param_distributions={
            "model__n_estimators": [100, 160, 240, 320],
            "model__max_depth": [2, 3, 4, 5],
            "model__learning_rate": [0.03, 0.05, 0.08, 0.1],
            "model__min_child_weight": [1, 3, 5],
            "model__subsample": [0.8, 0.9, 1.0],
            "model__colsample_bytree": [0.8, 0.9, 1.0],
        },
        n_iter=20,
        scoring="neg_root_mean_squared_error",
        cv=_cv(),
        random_state=SEED,
        n_jobs=1,
        refit=True,
        error_score="raise",
    )
    random_search.fit(x_fit, y_fit)
    random_best_val_rmse = _rmse(y_val, random_search.best_estimator_.predict(x_val))
    random_best_cv_rmse = float(-random_search.best_score_)
    random_best_params = {
        key.replace("model__", ""): value for key, value in random_search.best_params_.items()
    }
    for index, cv_row in pd.DataFrame(random_search.cv_results_).iterrows():
        params = _search_row_params(cv_row)
        candidate = _pipeline(
            freq_counts,
            XGBRegressor(
                **params,
                objective="reg:squarederror",
                eval_metric="rmse",
                tree_method="hist",
                n_jobs=1,
                random_state=SEED,
            ),
        )
        candidate_cv_mean = float(-cv_row["mean_test_score"])
        candidate_cv_std = float(cv_row["std_test_score"])
        candidate_val_rmse, _, _ = _evaluate_pipeline(candidate, x_fit, y_fit, x_val, y_val)
        log_rows.append(
            _log_row(
                run_id=f"TASK56_RANDOM_{index + 1:02d}",
                model="RandomizedSearchCV-XGBRegressor",
                data_version=data_version,
                params=params,
                cv_mean=candidate_cv_mean,
                cv_std=candidate_cv_std,
                val_rmse=candidate_val_rmse,
                notes="Randomized-search trial; CV and validation use training data only; test metrics blank.",
            )
        )

    log = pd.DataFrame(log_rows, columns=LOG_COLUMNS)
    assert len(log) >= 12
    assert list(log.columns) == LOG_COLUMNS
    assert log["data_version"].eq(data_version).all()
    assert log[["test_rmse", "test_mae", "test_r2"]].eq("").all().all()
    assert not log["run_id"].eq("FINAL").any()
    log_path = ROOT / "experiments" / "experiment_log.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log.to_csv(log_path, index=False)

    report_path = ROOT / "reports" / "partB_eta_model.md"
    existing_report = report_path.read_text(encoding="utf-8")
    marker = "\n## Validation split protocol\n"
    if marker in existing_report:
        existing_report = existing_report.split(marker, 1)[0].rstrip()
    task56_report = _render_task56(
        split_sizes=(len(x_fit), len(x_val)),
        rf_params=rf_params,
        rf_oob_r2=rf_oob_r2,
        rf_val_r2=rf_val_r2,
        rf_val_rmse=rf_val_rmse,
        rf_impurity=rf_impurity,
        rf_permutation=rf_permutation,
        xgb_params=xgb_direct_params,
        xgb_best_iteration=xgb_best_iteration,
        xgb_val_rmse=xgb_val_rmse,
        xgb_val_r2=xgb_val_r2,
        grid_params=grid_best_params,
        grid_best_cv_rmse=grid_best_cv_rmse,
        grid_best_val_rmse=grid_best_val_rmse,
        random_params=random_best_params,
        random_best_cv_rmse=random_best_cv_rmse,
        random_best_val_rmse=random_best_val_rmse,
        log_rows=len(log),
    )
    report_path.write_text(existing_report + "\n\n" + task56_report + "\n", encoding="utf-8")

    print(f"Validation split: {len(x_fit)} train / {len(x_val)} validation")
    print(f"RF OOB R2: {rf_oob_r2:.6f} | validation R2: {rf_val_r2:.6f} | validation RMSE: {rf_val_rmse:.6f}")
    print(f"XGB best iteration: {int(xgb_best_iteration)} | validation R2: {xgb_val_r2:.6f} | validation RMSE: {xgb_val_rmse:.6f}")
    print(f"GridSearchCV best CV RMSE: {grid_best_cv_rmse:.6f} | validation RMSE: {grid_best_val_rmse:.6f}")
    print(f"RandomizedSearchCV best CV RMSE: {random_best_cv_rmse:.6f} | validation RMSE: {random_best_val_rmse:.6f}")
    print(f"Wrote {log_path.relative_to(ROOT)} with {len(log)} rows")
    print(f"Wrote {report_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
