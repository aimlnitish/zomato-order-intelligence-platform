"""Part B Stage 1 Tasks 1-4: ETA features and linear-family models."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import FunctionTransformer, Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features import build_features  # noqa: E402


SEED = 42
TARGET = "delivery_time_min"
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
ALPHA_GRID = np.logspace(-4, 4, 9)


def _cv() -> KFold:
    return KFold(n_splits=5, shuffle=True, random_state=SEED)


def _feature_pipeline(freq_counts: dict[int, int]) -> FunctionTransformer:
    return FunctionTransformer(
        build_features,
        kw_args={"freq_counts": freq_counts},
        validate=False,
    )


def _preprocessor() -> ColumnTransformer:
    numeric = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(drop="first", handle_unknown="ignore"),
            ),
        ]
    )
    return ColumnTransformer(
        [
            ("num", numeric, NUMERIC_FEATURES),
            ("cat", categorical, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def _pipeline(freq_counts: dict[int, int], estimator) -> Pipeline:
    return Pipeline(
        [
            ("feature_builder", _feature_pipeline(freq_counts)),
            ("preprocess", _preprocessor()),
            ("model", estimator),
        ]
    )


def _validate_feature_frame(features: pd.DataFrame) -> None:
    """Fail loudly if pandas extension missing values can reach sklearn."""

    timestamp_columns = ["order_hour", "hour_sin", "hour_cos", "is_peak_hour"]
    for column in timestamp_columns:
        assert features[column].notna().any(), f"{column} is entirely missing"
    for column in NUMERIC_FEATURES:
        assert pd.api.types.is_float_dtype(features[column]), (
            f"{column} must be float64 before sklearn, got {features[column].dtype}"
        )
    for column in CATEGORICAL_FEATURES:
        assert features[column].dtype == object, (
            f"{column} must be an object column before sklearn, got {features[column].dtype}"
        )
    for value in features.to_numpy(dtype=object).ravel():
        assert value is not pd.NA and value is not pd.NaT, (
            "pd.NA or pd.NaT reached the sklearn boundary"
        )


def _rmse_cv(pipeline: Pipeline, x: pd.DataFrame, y: pd.Series) -> tuple[float, float]:
    scores = cross_validate(
        pipeline,
        x,
        y,
        cv=_cv(),
        scoring="neg_root_mean_squared_error",
        n_jobs=1,
        return_train_score=False,
    )["test_score"]
    rmse = -scores
    return float(rmse.mean()), float(rmse.std())


def _fit_alpha_grid(
    model_name: str,
    estimator_factory,
    freq_counts: dict[int, int],
    x: pd.DataFrame,
    y: pd.Series,
) -> tuple[float, list[dict[str, float]]]:
    results = []
    for alpha in ALPHA_GRID:
        pipeline = _pipeline(freq_counts, estimator_factory(float(alpha)))
        mean_rmse, std_rmse = _rmse_cv(pipeline, x, y)
        results.append({"alpha": float(alpha), "cv_rmse_mean": mean_rmse, "cv_rmse_std": std_rmse})
        print(f"{model_name} alpha={alpha:.8g}: CV RMSE={mean_rmse:.6f} +/- {std_rmse:.6f}")
    best = min(results, key=lambda row: row["cv_rmse_mean"])
    return best["alpha"], results


def _format_number(value: float) -> str:
    return f"{value:.6f}"


def _markdown_table(headers: list[str], rows: list[list[object]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    lines.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)
    return "\n".join(lines)


def _leakage_rows() -> list[list[str]]:
    return [
        ["order_id", "Excluded", "Unique identifier; not a generalizable serving predictor."],
        ["customer_id", "Excluded", "Identifier; customer history is not represented as a stable feature here."],
        ["restaurant_id", "Included as frequency", "Raw identifier is not passed to the estimator; training-only frequency encoding is used."],
        ["order_ts", "Included as derived features", "Raw timestamp is excluded; hour, peak and cyclic time features are derived."],
        ["city", "Included", "Order-time location category."],
        ["items", "Included", "Known from the order."],
        ["order_value_inr", "Included", "Known basket value at order placement."],
        ["distance_km", "Included", "Known order-to-restaurant distance estimate."],
        ["prep_time_min", "Excluded", "Per-order availability at customer ETA time is not established by the generator."],
        ["rider_load", "Excluded", "Availability at customer ETA time is not established by the generator."],
        ["weather", "Included", "Order-time/contextual category in the supplied data."],
        ["payment_mode", "Included", "Known payment selection."],
        ["promo_used", "Included", "Known promotion choice."],
        ["delivery_time_min", "Excluded", "Prediction target."],
        ["cancelled", "Excluded", "Outcome information unavailable for ETA prediction."],
        ["refund_issued", "Excluded", "Post-outcome information and explicit leakage field."],
        ["is_value_outlier", "Excluded", "Part A audit metadata, not a serving feature."],
    ]


def main() -> None:
    np.random.seed(SEED)
    train = pd.read_csv(ROOT / "data" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv")
    x_train = train.drop(columns=[TARGET])
    y_train = train[TARGET]
    x_test = test.drop(columns=[TARGET])
    y_test = test[TARGET]

    freq_counts = train["restaurant_id"].value_counts().to_dict()
    print(f"Training rows: {len(train)} | test rows: {len(test)}")
    print(f"Training restaurant frequency entries: {len(freq_counts)}")
    feature_probe = build_features(x_train, freq_counts)
    _validate_feature_frame(feature_probe)
    print(
        "Timestamp-derived non-missing counts: "
        + ", ".join(
            f"{column}={int(feature_probe[column].notna().sum())}"
            for column in ["order_hour", "hour_sin", "hour_cos", "is_peak_hour"]
        )
    )

    baseline_value = float(y_train.mean())
    baseline_test_rmse = float(
        np.sqrt(mean_squared_error(y_test, np.full(len(y_test), baseline_value)))
    )
    print(f"Baseline training mean: {baseline_value:.6f}")
    print(f"Baseline test RMSE (reporting figure only): {baseline_test_rmse:.6f}")

    linear = _pipeline(freq_counts, LinearRegression())
    linear_cv_mean, linear_cv_std = _rmse_cv(linear, x_train, y_train)
    linear.fit(x_train, y_train)
    transformed = linear.named_steps["preprocess"].transform(
        linear.named_steps["feature_builder"].transform(x_train)
    )
    dense = transformed.toarray() if hasattr(transformed, "toarray") else np.asarray(transformed)
    design = np.column_stack([np.ones(len(dense)), dense])
    rank = int(np.linalg.matrix_rank(design))
    expected_rank = int(design.shape[1])
    assert rank == expected_rank, f"Rank deficiency: rank={rank}, expected={expected_rank}"
    print(f"Linear design matrix rank: {rank} / {expected_rank}")

    feature_names = linear.named_steps["preprocess"].get_feature_names_out()
    coefficients = linear.named_steps["model"].coef_
    top_coefficients = sorted(
        zip(feature_names, coefficients), key=lambda item: abs(item[1]), reverse=True
    )[:3]
    print("Top linear coefficients:")
    for name, value in top_coefficients:
        print(f"  {name}: {value:.6f}")

    knn_results = []
    for k in range(3, 32, 2):
        mean_rmse, std_rmse = _rmse_cv(
            _pipeline(freq_counts, KNeighborsRegressor(n_neighbors=k)), x_train, y_train
        )
        knn_results.append({"k": k, "cv_rmse_mean": mean_rmse, "cv_rmse_std": std_rmse})
        print(f"KNN k={k}: CV RMSE={mean_rmse:.6f} +/- {std_rmse:.6f}")
    best_knn = min(knn_results, key=lambda row: row["cv_rmse_mean"])
    print(f"Best KNN: k={best_knn['k']} | CV RMSE={best_knn['cv_rmse_mean']:.6f}")

    regularized = {}
    for model_name, factory in {
        "Ridge": lambda alpha: Ridge(alpha=alpha),
        "Lasso": lambda alpha: Lasso(alpha=alpha, max_iter=100_000, random_state=SEED),
        "ElasticNet": lambda alpha: ElasticNet(
            alpha=alpha, l1_ratio=0.5, max_iter=100_000, random_state=SEED
        ),
    }.items():
        selected_alpha, grid_results = _fit_alpha_grid(
            model_name, factory, freq_counts, x_train, y_train
        )
        selected_pipeline = _pipeline(freq_counts, factory(selected_alpha)).fit(x_train, y_train)
        selected_model = selected_pipeline.named_steps["model"]
        zero_features = []
        if model_name == "Lasso":
            selected_names = selected_pipeline.named_steps["preprocess"].get_feature_names_out()
            zero_features = [
                name for name, coefficient in zip(selected_names, selected_model.coef_)
                if coefficient == 0.0
            ]
            print(f"Lasso exact-zero coefficients: {len(zero_features)}")
        regularized[model_name] = {
            "alpha": selected_alpha,
            "grid": grid_results,
            "zero_features": zero_features,
        }
        best_row = min(grid_results, key=lambda row: row["cv_rmse_mean"])
        print(
            f"Selected {model_name}: alpha={selected_alpha:.8g} | "
            f"CV RMSE={best_row['cv_rmse_mean']:.6f}"
        )

    data_hash = hashlib.sha256((ROOT / "data" / "train.csv").read_bytes()).hexdigest()
    report = _render_report(
        train=train,
        baseline_value=baseline_value,
        baseline_test_rmse=baseline_test_rmse,
        data_hash=data_hash,
        linear_cv=(linear_cv_mean, linear_cv_std),
        top_coefficients=top_coefficients,
        knn_results=knn_results,
        best_knn=best_knn,
        regularized=regularized,
        rank=rank,
        expected_rank=expected_rank,
    )
    report_path = ROOT / "reports" / "partB_eta_model.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    print(f"Wrote {report_path.relative_to(ROOT)}")


def _render_report(
    *,
    train: pd.DataFrame,
    baseline_value: float,
    baseline_test_rmse: float,
    data_hash: str,
    linear_cv: tuple[float, float],
    top_coefficients: list[tuple[str, float]],
    knn_results: list[dict[str, float]],
    best_knn: dict[str, float],
    regularized: dict[str, dict],
    rank: int,
    expected_rank: int,
) -> str:
    coefficient_rows = []
    for name, value in top_coefficients:
        interpretation = "Signed change in predicted minutes for a one-unit change after preprocessing."
        if name.startswith("cat__"):
            interpretation = "Difference from the dropped first (baseline) category within this categorical feature."
        coefficient_rows.append([name, _format_number(value), interpretation])

    knn_rows = [
        [int(row["k"]), _format_number(row["cv_rmse_mean"]), _format_number(row["cv_rmse_std"])]
        for row in knn_results
    ]
    regularized_sections = []
    for model_name, details in regularized.items():
        grid_rows = [
            [
                f"{row['alpha']:.8g}",
                _format_number(row["cv_rmse_mean"]),
                _format_number(row["cv_rmse_std"]),
            ]
            for row in details["grid"]
        ]
        section = (
            f"### {model_name}\n\n"
            f"Selected alpha: `{details['alpha']:.8g}`.\n\n"
            + _markdown_table(["Alpha", "CV RMSE mean", "CV RMSE std"], grid_rows)
        )
        if model_name == "Lasso":
            zero_features = details["zero_features"]
            section += (
                f"\n\nLasso set **{len(zero_features)}** coefficients exactly to zero. "
                "The zero-coefficient features are:\n\n"
                + ", ".join(f"`{name}`" for name in zero_features)
                + "\n\nLasso's L1 penalty can produce exact zeros, while Ridge's L2 penalty generally shrinks coefficients without selecting exact zeros."
            )
        regularized_sections.append(section)

    leakage_table = _markdown_table(
        ["Original field", "Decision", "Reason"], _leakage_rows()
    )
    return f"""# Part B ETA Model — Stage 1 (Tasks 1–4)

## Business problem and evaluation

The business problem is to estimate delivery time for a customer-facing ETA. The target is
`delivery_time_min`, and the primary metric is RMSE in minutes. The training-mean baseline
predicts the training mean for every test order. Its test result is reported for context only,
not for model selection. The later Stage 1 success criterion is at least a 30% reduction in
test RMSE relative to this baseline; no final model decision is made in B1.

Training rows: **{len(train)}**. The Part A `data/train.csv` SHA-256 is
`{data_hash}`. The original Part A split is preserved.

Training mean: **{baseline_value:.6f} minutes**
Baseline test RMSE (reporting figure only): **{baseline_test_rmse:.6f} minutes**

## Feature engineering and leakage register

`build_features(df, freq_counts)` is the shared first pipeline step. It joins restaurant
attributes, parses the two supported timestamp formats explicitly, derives hour, peak-hour,
sine and cosine features, applies training-only restaurant frequency encoding with unseen IDs
mapped to zero, and creates distance-by-rain and distance-band features.

The per-order `prep_time_min` and `rider_load` fields are excluded because the synthetic
generator does not establish that either is available when the customer receives an ETA.
Restaurant-level `avg_prep_min` is a separate static restaurant attribute and is included; it
must not be confused with the excluded per-order preparation field. The same feature list and
feature-builder path are used in all B1 pipelines.

{leakage_table}

## Preprocessing

Numeric columns use training-fitted median imputation followed by standard scaling. Categorical
columns use training-fitted most-frequent imputation followed by
`OneHotEncoder(drop="first", handle_unknown="ignore")`. The dropped first category is the
baseline for dummy-variable coefficients. No test rows are used for fitting preprocessing,
frequency counts, model selection or regularisation strength.

## Linear regression

The linear regression pipeline's 5-fold shuffled CV RMSE was
**{linear_cv[0]:.6f} ± {linear_cv[1]:.6f}** minutes.

### Three largest coefficients by absolute magnitude

{_markdown_table(["Feature", "Signed coefficient (minutes)", "Interpretation"], coefficient_rows)}

For one-hot features, the coefficient is relative to the first category dropped by the encoder,
not an absolute category effect. The coefficient signs indicate direction after the complete
preprocessing transformation.

## KNN regression

Every odd `k` from 3 through 31 was evaluated with shuffled 5-fold CV using `random_state=42`.

{_markdown_table(["k", "CV RMSE mean", "CV RMSE std"], knn_rows)}

Best KNN by CV only: **k={int(best_knn['k'])}**, CV RMSE **{best_knn['cv_rmse_mean']:.6f}** minutes.

## Regularisation

Each model used the same 5-fold reproducible CV protocol and the following nine-value
logarithmic alpha grid: `{', '.join(f'{value:.8g}' for value in ALPHA_GRID)}`.

{chr(10).join(regularized_sections)}

## Linear design-matrix rank check

After fitting the training preprocessing, the dense design matrix with an explicit intercept had
rank **{rank}** and **{expected_rank}** columns. The equality check passed, confirming no rank
deficiency in the linear design.

## Limitations and B1 boundary

This report covers only B1 Tasks 1–4. Random Forest, XGBoost, tree importance, exhaustive or
randomized searches, final model selection, final residual analysis and the final saved ETA
pipeline are intentionally deferred to later approved work. The baseline test RMSE is a
reporting figure only; no B1 model is declared final.
"""


if __name__ == "__main__":
    main()
