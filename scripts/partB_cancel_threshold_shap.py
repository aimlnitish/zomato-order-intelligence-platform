"""Part B Stage 2 Tasks 14-15: threshold selection and XGBoost SHAP analysis."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FunctionTransformer, Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features import build_features  # noqa: E402

SEED = 42
FN_COST = 120
FP_COST = 15
NUMERIC = ["items", "order_value_inr", "distance_km", "promo_used", "rating", "avg_prep_min", "price_tier", "order_hour", "is_peak_hour", "hour_sin", "hour_cos", "restaurant_frequency", "distance_rain_interaction"]
CATEGORICAL = ["city", "weather", "payment_mode", "cuisine", "distance_band"]
PROHIBITED = {"cancelled", "refund_issued", "delivery_time_min", "order_id", "customer_id", "prep_time_min", "rider_load", "is_value_outlier"}


def _preprocessor(drop: str | None) -> ColumnTransformer:
    return ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), NUMERIC),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(drop=drop, handle_unknown="ignore"))]), CATEGORICAL),
    ], remainder="drop")


def _logistic_pipeline(freq_counts: dict[int, int]) -> Pipeline:
    return Pipeline([
        ("feature_builder", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts}, validate=False)),
        ("preprocess", _preprocessor("first")),
        ("model", LogisticRegression()),
    ])


def _xgb_pipeline(freq_counts: dict[int, int], scale_pos_weight: float) -> Pipeline:
    return Pipeline([
        ("feature_builder", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts}, validate=False)),
        ("preprocess", _preprocessor(None)),
        ("model", XGBClassifier(n_estimators=250, max_depth=4, learning_rate=0.05, subsample=0.85, colsample_bytree=0.85, reg_lambda=1.0, objective="binary:logistic", eval_metric="logloss", scale_pos_weight=scale_pos_weight, random_state=SEED, tree_method="hist", n_jobs=2, verbosity=0)),
    ])


def _classification_metrics(y: pd.Series, pred: np.ndarray) -> dict[str, object]:
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp), "precision": float(precision_score(y, pred, zero_division=0)), "recall": float(recall_score(y, pred, zero_division=0)), "f1": float(f1_score(y, pred, zero_division=0))}


def _cost(metrics: dict[str, object], n: int) -> float:
    return float((FN_COST * metrics["fn"] + FP_COST * metrics["fp"]) / n * 1000)


def _fmt(value: float, digits: int = 6) -> str:
    return f"{value:.{digits}f}"


def _table(rows, headers):
    return "| " + " | ".join(headers) + " |\n| " + " | ".join(["---"] * len(headers)) + " |\n" + "\n".join("| " + " | ".join(map(str, row)) + " |" for row in rows)


def _shap_matrix(values, n_features: int) -> np.ndarray:
    if isinstance(values, list):
        values = values[1] if len(values) > 1 else values[0]
    values = np.asarray(values)
    if values.ndim == 3:
        if values.shape[-1] == 2:
            values = values[:, :, 1]
        elif values.shape[1] == 2:
            values = values[:, 1, :]
        else:
            raise AssertionError(f"Unexpected SHAP shape: {values.shape}")
    assert values.shape == (len(values), n_features), f"SHAP/features shape mismatch: {values.shape}, {n_features}"
    return values


def main() -> None:
    np.random.seed(SEED)
    train = pd.read_csv(ROOT / "data" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv")
    x_train, y_train = train.drop(columns=["cancelled"]), train["cancelled"]
    x_test, y_test = test.drop(columns=["cancelled"]), test["cancelled"]
    full_freq = x_train["restaurant_id"].value_counts().to_dict()
    probe = build_features(x_train, full_freq)
    assert not PROHIBITED.intersection(probe.columns)

    oof = np.full(len(x_train), np.nan, dtype=float)
    assignments = np.zeros(len(x_train), dtype=int)
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold, (fit_idx, valid_idx) in enumerate(splitter.split(x_train, y_train), 1):
        fold_freq = x_train.iloc[fit_idx]["restaurant_id"].value_counts().to_dict()
        model = _logistic_pipeline(fold_freq).fit(x_train.iloc[fit_idx], y_train.iloc[fit_idx])
        oof[valid_idx] = model.predict_proba(x_train.iloc[valid_idx])[:, 1]
        assignments[valid_idx] += 1
        print(f"OOF fold {fold}: {len(valid_idx)} validation rows")
    assert np.all(assignments == 1), "OOF assignment coverage is not exactly one per row"
    assert np.isfinite(oof).all() and ((oof >= 0) & (oof <= 1)).all()

    sweep_rows = []
    thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)
    for threshold in thresholds:
        metrics = _classification_metrics(y_train, (oof >= threshold).astype(int))
        sweep_rows.append({"threshold": float(threshold), **metrics, "cost_per_1000": _cost(metrics, len(y_train))})
    sweep = pd.DataFrame(sweep_rows)
    sweep.to_csv(ROOT / "reports" / "cancel_threshold_sweep.csv", index=False)
    best_cost = sweep["cost_per_1000"].min()
    candidates = sweep[np.isclose(sweep["cost_per_1000"], best_cost, rtol=0, atol=0)].sort_values(["recall", "threshold"], ascending=[False, False])
    selected = candidates.iloc[0]
    selected_threshold = float(selected["threshold"])
    assert 0.05 <= selected_threshold <= 0.95
    at05 = sweep.loc[np.isclose(sweep["threshold"], 0.50)].iloc[0]
    oof_reduction = float(at05.cost_per_1000 - selected.cost_per_1000)
    oof_reduction_pct = float(oof_reduction / at05.cost_per_1000 * 100) if at05.cost_per_1000 else 0.0

    final_logistic = _logistic_pipeline(full_freq).fit(x_train, y_train)
    test_prob = final_logistic.predict_proba(x_test)[:, 1]
    test_selected = _classification_metrics(y_test, (test_prob >= selected_threshold).astype(int))
    test_05 = _classification_metrics(y_test, (test_prob >= 0.50).astype(int))
    test_selected_cost = _cost(test_selected, len(y_test))
    test_05_cost = _cost(test_05, len(y_test))

    threshold_payload = {"threshold": selected_threshold, "selection_method": "minimum OOF cost per 1,000 orders; ties by higher recall then higher threshold", "positive_class": 1, "false_negative_cost_inr": FN_COST, "false_positive_cost_inr": FP_COST, "random_state": SEED, "cv_folds": 5, "oof_cost_per_1000": float(selected.cost_per_1000), "oof_precision": float(selected.precision), "oof_recall": float(selected.recall), "oof_f1": float(selected.f1)}
    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "models" / "cancel_threshold.json").write_text(json.dumps(threshold_payload, indent=2) + "\n", encoding="utf-8")

    xgb = _xgb_pipeline(full_freq, float((y_train == 0).sum() / (y_train == 1).sum())).fit(x_train, y_train)
    transformed_test = xgb.named_steps["preprocess"].transform(xgb.named_steps["feature_builder"].transform(x_test))
    estimator = xgb.named_steps["model"]
    feature_names = np.asarray(xgb.named_steps["preprocess"].get_feature_names_out())
    assert transformed_test.shape[1] == len(feature_names)
    xgb_prob = estimator.predict_proba(transformed_test)[:, 1]
    explainer = shap.TreeExplainer(estimator)
    shap_values = _shap_matrix(explainer.shap_values(transformed_test), transformed_test.shape[1])
    expected = explainer.expected_value
    if isinstance(expected, (list, np.ndarray)):
        expected = np.asarray(expected).reshape(-1)[-1]
    base_value = float(expected)
    margins = estimator.predict(transformed_test, output_margin=True)
    additivity = []
    for idx in [int(np.argmax(xgb_prob)), int(np.argsort(xgb_prob)[len(xgb_prob) // 2]), int(np.argmin(xgb_prob))]:
        error = abs(base_value + float(shap_values[idx].sum()) - float(margins[idx]))
        assert error < 1e-4, f"SHAP additivity failed for test index {idx}: {error}"
        additivity.append((idx, error))
    global_importance = pd.DataFrame({"feature": feature_names, "mean_absolute_shap": np.abs(shap_values).mean(axis=0)}).sort_values("mean_absolute_shap", ascending=False).reset_index(drop=True)
    selected_indices = [int(np.argmax(xgb_prob)), int(np.argsort(xgb_prob)[len(xgb_prob) // 2]), int(np.argmin(xgb_prob))]
    labels = ["Highest-risk", "Median-risk", "Lowest-risk"]
    explanations = []
    for label, idx in zip(labels, selected_indices):
        top = np.argsort(np.abs(shap_values[idx]))[-3:][::-1]
        explanations.append({"label": label, "idx": idx, "order_id": x_test.iloc[idx]["order_id"], "actual": int(y_test.iloc[idx]), "prob": float(xgb_prob[idx]), "base": base_value, "contributions": [(feature_names[j], float(shap_values[idx, j])) for j in top]})

    existing = (ROOT / "reports" / "partB_cancel_risk.md").read_text(encoding="utf-8")
    marker = "\n## Task 14 — OOF threshold optimization\n"
    if marker in existing:
        existing = existing.split(marker, 1)[0].rstrip() + "\n"
    report = existing + f'''\n## Task 14 — OOF threshold optimization

The selected Task 12 model, default logistic regression, was refit in five training-only OOF folds using `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`. Each fold used restaurant frequencies and preprocessing fitted only on its fold's fitting rows. Every training row received exactly one finite OOF probability.

## OOF threshold sweep summary

Thresholds from 0.05 through 0.95 inclusive at 0.01 increments were evaluated. The full sweep is saved in `reports/cancel_threshold_sweep.csv`. The selected threshold is **{selected_threshold:.2f}**, with minimum OOF cost **₹{selected.cost_per_1000:.2f} per 1,000 orders**.

{_table([["Selected threshold", f"{selected_threshold:.2f}"], ["TP / TN / FP / FN", f"{int(selected.tp)} / {int(selected.tn)} / {int(selected.fp)} / {int(selected.fn)}"], ["Precision", _fmt(selected.precision)], ["Recall", _fmt(selected.recall)], ["F1", _fmt(selected.f1)], ["Threshold 0.50 cost/1,000", f"₹{at05.cost_per_1000:.2f}"], ["OOF cost reduction", f"₹{oof_reduction:.2f} ({oof_reduction_pct:.2f}%)"]], ["Measure", "OOF result"])}

Ties were resolved by higher recall and then higher threshold, as specified. Threshold selection used no test rows.

## Held-out test evaluation

After the threshold was fixed, a fresh default logistic regression was fitted on all training rows and evaluated on the held-out test set.

{_table([["Selected OOF threshold", str(selected_threshold), f"{test_selected['tn']} / {test_selected['fp']} / {test_selected['fn']} / {test_selected['tp']}", _fmt(test_selected['precision']), _fmt(test_selected['recall']), _fmt(test_selected['f1']), f"₹{test_selected_cost:.2f}"], ["0.50", "0.50", f"{test_05['tn']} / {test_05['fp']} / {test_05['fn']} / {test_05['tp']}", _fmt(test_05['precision']), _fmt(test_05['recall']), _fmt(test_05['f1']), f"₹{test_05_cost:.2f}"]], ["Evaluation", "Threshold", "TN / FP / FN / TP", "Precision", "Recall", "F1", "Cost/1,000"])}

The threshold artifact is `models/cancel_threshold.json`. It stores the selected threshold, cost assumptions, OOF metrics, seed, and fold count. No fitted cancellation pipeline was saved; that is Task 16.

## Task 15 — XGBoost SHAP explainability

XGBoost was fitted separately for explainability using the leak-free feature pipeline, full one-hot encoding, training-derived frequencies, CPU histogram trees, and training-class `scale_pos_weight`. It is not the Task 12 winner and does not replace the selected logistic model.

## Global SHAP feature importance

SHAP values were calculated on the test set with `shap.TreeExplainer`. Mean absolute SHAP magnitude is an explanatory association measure, not a causal effect.

{_table([[i + 1, row.feature, _fmt(row.mean_absolute_shap)] for i, row in global_importance.head(5).iterrows()], ["Rank", "Feature", "Mean absolute SHAP"])}

## Individual high-, median-, and low-risk order explanations

The three orders were selected deterministically by highest, middle sorted position, and lowest XGBoost predicted cancellation probability. `order_id` is shown only for traceability and was not a model input.

'''
    for item in explanations:
        contrib_text = "; ".join(f"`{feature}` {value:+.6f}" for feature, value in item["contributions"])
        report += f"**{item['label']} order** — order_id `{item['order_id']}`, actual cancellation `{item['actual']}`, XGBoost probability `{item['prob']:.6f}`, SHAP base value `{item['base']:.6f}`. Largest signed contributions: {contrib_text}. Positive contributions move the raw cancellation-risk margin upward; negative contributions move it downward. These are model explanations, not causal claims.\n\n"
    report += f'''## SHAP numerical verification

For the three selected orders, all feature SHAP contributions plus the base value were compared with the XGBoost raw output margin, not probability. All assertions passed with absolute errors: {", ".join(f"index {idx}={error:.3e}" for idx, error in additivity)}; the required tolerance was `1e-4`.

SHAP values decompose a model output relative to its expected base value. A positive value increases the raw cancellation-risk output and a negative value decreases it; these values describe associations learned by the XGBoost model, not causes. The explainer is intentionally separate from the selected logistic-regression production candidate.

## Tasks 14–15 conclusions and Task 16 pending

The threshold was selected from training OOF cost only, then evaluated once on held-out test data. XGBoost SHAP provides global and individual explanations with raw-margin additivity verification. Task 16 remains pending; no final cancellation pipeline was created.
'''
    (ROOT / "reports" / "partB_cancel_risk.md").write_text(report, encoding="utf-8")
    print(f"Selected threshold={selected_threshold:.2f}; OOF cost/1000=₹{selected.cost_per_1000:.2f}")
    print(f"Test cost/1000: selected=₹{test_selected_cost:.2f}; 0.50=₹{test_05_cost:.2f}")
    print("Top SHAP features: " + ", ".join(global_importance.head(5).feature))
    print("SHAP additivity checks passed: " + ", ".join(f"{idx}={error:.3e}" for idx, error in additivity))


if __name__ == "__main__":
    main()
