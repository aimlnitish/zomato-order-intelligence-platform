"""Part B Stage 2 Tasks 12-13: cancellation model comparison and trees."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FunctionTransformer, Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features import build_features  # noqa: E402

SEED = 42
NUMERIC = ["items", "order_value_inr", "distance_km", "promo_used", "rating", "avg_prep_min", "price_tier", "order_hour", "is_peak_hour", "hour_sin", "hour_cos", "restaurant_frequency", "distance_rain_interaction"]
CATEGORICAL = ["city", "weather", "payment_mode", "cuisine", "distance_band"]
PROHIBITED = {"cancelled", "refund_issued", "delivery_time_min", "order_id", "customer_id", "prep_time_min", "rider_load", "is_value_outlier"}


def _preprocessor(drop: str | None) -> ColumnTransformer:
    return ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), NUMERIC),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(drop=drop, handle_unknown="ignore"))]), CATEGORICAL),
    ], remainder="drop")


def _pipeline(freq_counts: dict[int, int], estimator, *, sampler=None, drop="first"):
    steps = [("feature_builder", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts}, validate=False)), ("preprocess", _preprocessor(drop))]
    if sampler is not None:
        steps.append(("sampler", sampler))
    steps.append(("model", estimator))
    return ImbPipeline(steps) if sampler is not None else Pipeline(steps)


def _models():
    return {
        "Default Logistic Regression": lambda: _pipeline({}, LogisticRegression()),
        "Balanced Logistic Regression": lambda: _pipeline({}, LogisticRegression(class_weight="balanced")),
        "SMOTE Logistic Regression": lambda: _pipeline({}, LogisticRegression(), sampler=SMOTE(random_state=SEED, k_neighbors=5)),
        "Balanced Random Forest": lambda: _pipeline({}, RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=SEED, n_jobs=2, min_samples_leaf=2), drop=None),
        "XGBoost": lambda: _pipeline({}, XGBClassifier(n_estimators=250, max_depth=4, learning_rate=0.05, subsample=0.85, colsample_bytree=0.85, reg_lambda=1.0, objective="binary:logistic", eval_metric="logloss", scale_pos_weight=1.0, random_state=SEED, tree_method="hist", n_jobs=2, verbosity=0), drop=None),
    }


def _fit_pipeline(factory, x, y):
    # The factory is rebuilt per fold so no fitted state is shared.
    return factory().fit(x, y)


def _metrics(y, pred, prob):
    return {"precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred, zero_division=0), "f1": f1_score(y, pred, zero_division=0), "pr_auc": average_precision_score(y, prob), "roc_auc": roc_auc_score(y, prob)}


def _cv_models(x, y, folds):
    rows = []
    for name in _models():
        for fold, (train_idx, valid_idx) in enumerate(folds, 1):
            x_fold, x_valid = x.iloc[train_idx], x.iloc[valid_idx]
            y_fold, y_valid = y.iloc[train_idx], y.iloc[valid_idx]
            freq = x_fold["restaurant_id"].value_counts().to_dict()
            # Build the requested model with this fold's training-only frequency counts.
            model_builders = {
                "Default Logistic Regression": lambda: _pipeline(freq, LogisticRegression()),
                "Balanced Logistic Regression": lambda: _pipeline(freq, LogisticRegression(class_weight="balanced")),
                "SMOTE Logistic Regression": lambda: _pipeline(freq, LogisticRegression(), sampler=SMOTE(random_state=SEED, k_neighbors=5)),
                "Balanced Random Forest": lambda: _pipeline(freq, RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=SEED, n_jobs=2, min_samples_leaf=2), drop=None),
                "XGBoost": lambda: _pipeline(freq, XGBClassifier(n_estimators=250, max_depth=4, learning_rate=0.05, subsample=0.85, colsample_bytree=0.85, reg_lambda=1.0, objective="binary:logistic", eval_metric="logloss", scale_pos_weight=float((y_fold == 0).sum() / (y_fold == 1).sum()), random_state=SEED, tree_method="hist", n_jobs=2, verbosity=0), drop=None),
            }
            if name == "SMOTE Logistic Regression":
                assert int(y_fold.sum()) > 5, "SMOTE k_neighbors=5 is invalid for a fold"
            model = model_builders[name]().fit(x_fold, y_fold)
            prob = model.predict_proba(x_valid)[:, 1]
            row = _metrics(y_valid, (prob >= 0.5).astype(int), prob)
            rows.append({"model": name, "fold": fold, **row})
            print(f"{name} fold {fold}: PR-AUC={row['pr_auc']:.6f}")
    return pd.DataFrame(rows)


def _tree_pipeline(freq, **kwargs):
    return _pipeline(freq, DecisionTreeClassifier(criterion="gini", random_state=SEED, **kwargs), drop=None)


def _tree_cv(x, y, folds):
    rows = []
    for max_depth in [2, 3, 4, 5, 6, 8]:
        for min_leaf in [1, 5, 10]:
            scores = []
            for train_idx, valid_idx in folds:
                x_fold, x_valid = x.iloc[train_idx], x.iloc[valid_idx]
                y_fold, y_valid = y.iloc[train_idx], y.iloc[valid_idx]
                model = _tree_pipeline(x_fold["restaurant_id"].value_counts().to_dict(), max_depth=max_depth, min_samples_leaf=min_leaf).fit(x_fold, y_fold)
                scores.append(average_precision_score(y_valid, model.predict_proba(x_valid)[:, 1]))
            rows.append({"max_depth": max_depth, "min_samples_leaf": min_leaf, "mean_pr_auc": float(np.mean(scores))})
    return pd.DataFrame(rows).sort_values("mean_pr_auc", ascending=False).reset_index(drop=True)


def _md_table(frame, columns, digits=6):
    out = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for _, row in frame.iterrows():
        vals = []
        for col in columns:
            value = row[col]
            vals.append(f"{value:.{digits}f}" if isinstance(value, (float, np.floating)) else str(value))
        out.append("| " + " | ".join(vals) + " |")
    return "\n".join(out)


def main():
    np.random.seed(SEED)
    train = pd.read_csv(ROOT / "data" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv")
    x_train, y_train = train.drop(columns=["cancelled"]), train["cancelled"]
    x_test, y_test = test.drop(columns=["cancelled"]), test["cancelled"]
    assert not PROHIBITED.intersection(build_features(x_train, x_train["restaurant_id"].value_counts().to_dict()).columns)
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(splitter.split(x_train, y_train))
    assert len(folds) == 5 and all(len(valid) > 0 for _, valid in folds)

    fold_results = _cv_models(x_train, y_train, folds)
    fold_path = ROOT / "reports" / "cancel_cv_fold_results.csv"
    fold_results.to_csv(fold_path, index=False)
    summary = fold_results.groupby("model", sort=False).agg(mean_precision=("precision", "mean"), mean_recall=("recall", "mean"), mean_f1=("f1", "mean"), mean_pr_auc=("pr_auc", "mean"), pr_auc_std=("pr_auc", "std"), mean_roc_auc=("roc_auc", "mean")).reset_index()
    ranked = summary.sort_values("mean_pr_auc", ascending=False).reset_index(drop=True)
    winner, runner = ranked.iloc[0], ranked.iloc[1]
    near_tie = float(winner.mean_pr_auc - runner.mean_pr_auc) < float(winner.pr_auc_std)

    full_freq = x_train["restaurant_id"].value_counts().to_dict()
    unpruned = _tree_pipeline(full_freq).fit(x_train, y_train)
    unpruned_train_pr = average_precision_score(y_train, unpruned.predict_proba(x_train)[:, 1])
    unpruned_test_pr = average_precision_score(y_test, unpruned.predict_proba(x_test)[:, 1])
    p0, p1 = (y_train == 0).mean(), (y_train == 1).mean()
    manual_gini = 1 - (p0 ** 2 + p1 ** 2)
    tree_gini = float(unpruned.named_steps["model"].tree_.impurity[0])
    assert abs(manual_gini - tree_gini) <= 1e-9

    pruning = _tree_cv(x_train, y_train, folds)
    chosen = pruning.iloc[0]
    pruned = _tree_pipeline(full_freq, max_depth=int(chosen.max_depth), min_samples_leaf=int(chosen.min_samples_leaf)).fit(x_train, y_train)
    pruned_train_pr = average_precision_score(y_train, pruned.predict_proba(x_train)[:, 1])
    pruned_test_pr = average_precision_score(y_test, pruned.predict_proba(x_test)[:, 1])
    names = pruned.named_steps["preprocess"].get_feature_names_out()
    rules = export_text(pruned.named_steps["model"], feature_names=list(names), max_depth=4)
    unpruned_gap, pruned_gap = unpruned_train_pr - unpruned_test_pr, pruned_train_pr - pruned_test_pr

    existing = (ROOT / "reports" / "partB_cancel_risk.md").read_text(encoding="utf-8")
    marker = "\n## Cross-validation model comparison\n"
    if marker in existing:
        existing = existing.split(marker, 1)[0].rstrip() + "\n"
    report = existing + f'''\n## Cross-validation model comparison

Task 12 uses one shared `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` split list for all five approaches. Each fold fits the feature builder, imputers, encoders, scalers, and model using only that fold's training rows. PR-AUC and ROC-AUC use probabilities; precision, recall, and F1 use class-1 predictions at threshold 0.5. SMOTE uses `k_neighbors=5`, `random_state=42`, and runs inside an `imblearn.pipeline.Pipeline` during fold training only. XGBoost uses CPU histogram trees and fold-specific `scale_pos_weight`.

{_md_table(summary, ["model", "mean_precision", "mean_recall", "mean_f1", "mean_pr_auc", "pr_auc_std", "mean_roc_auc"])}

Fold-level results were written to `reports/cancel_cv_fold_results.csv` (exactly five rows per approach).

## Model selection and near-tie assessment

The winner is **{winner['model']}**, selected strictly by the highest mean CV PR-AUC of **{winner['mean_pr_auc']:.6f}**. The runner-up is **{runner['model']}** with mean PR-AUC **{runner['mean_pr_auc']:.6f}**. The difference is **{winner['mean_pr_auc'] - runner['mean_pr_auc']:.6f}**. Using the top-ranked approach's fold PR-AUC standard deviation (**{winner['pr_auc_std']:.6f}**) as the reference, this is **{"a near tie" if near_tie else "not a near tie"}**. The test set was not used for this selection.

## Decision tree — unpruned

An unpruned `DecisionTreeClassifier(criterion="gini")` with unlimited depth was fitted on all training rows. Training PR-AUC is **{unpruned_train_pr:.6f}** and test PR-AUC is **{unpruned_test_pr:.6f}**. The test value is reported for Task 13 only and was not used for pruning.

## Decision tree — pruned

Pruning parameters were selected using only the shared five training folds, maximizing mean PR-AUC over `max_depth` in `[2, 3, 4, 5, 6, 8]` and `min_samples_leaf` in `[1, 5, 10]`. The selected parameters are `max_depth={int(chosen.max_depth)}` and `min_samples_leaf={int(chosen.min_samples_leaf)}`. Training PR-AUC is **{pruned_train_pr:.6f}** and test PR-AUC is **{pruned_test_pr:.6f}**.

The unpruned train-test PR-AUC gap is **{unpruned_gap:.6f}**; the pruned gap is **{pruned_gap:.6f}**. Pruning **{"reduced" if pruned_gap < unpruned_gap else "did not reduce"}** the observed generalization gap. This comparison is descriptive and does not claim universal improvement.

## Decision-tree root Gini calculation

For the training target, `p0={p0:.6f}` and `p1={p1:.6f}`. Therefore the manually calculated root impurity is `1 - (p0² + p1²) = {manual_gini:.12f}`. The fitted tree root impurity is **{tree_gini:.12f}**; the absolute difference is `{abs(manual_gini - tree_gini):.3e}`, passing the `1e-9` assertion.

## Pruned decision-tree rules

Rules below are from the pruned tree, limited to displayed depth 4:

```text
{rules.rstrip()}
```

## Task 12–13 conclusions

Task 12 compares the five required approaches under identical training-only folds and selects by mean PR-AUC. Task 13 reports the unpruned and training-selected pruned tree, including the root Gini verification and readable rules. Tasks 14–16 remain pending; no threshold optimization, SHAP analysis, final cancellation pipeline, or threshold JSON was created.
'''
    (ROOT / "reports" / "partB_cancel_risk.md").write_text(report, encoding="utf-8")
    print(f"Winner: {winner['model']} | mean PR-AUC={winner['mean_pr_auc']:.6f} | runner-up={runner['model']}")
    print(f"Unpruned tree train/test PR-AUC: {unpruned_train_pr:.6f}/{unpruned_test_pr:.6f}")
    print(f"Pruned tree parameters: max_depth={int(chosen.max_depth)}, min_samples_leaf={int(chosen.min_samples_leaf)}")
    print(f"Pruned tree train/test PR-AUC: {pruned_train_pr:.6f}/{pruned_test_pr:.6f}")
    print(f"Root Gini: manual={manual_gini:.12f}, fitted={tree_gini:.12f}")


if __name__ == "__main__":
    main()
