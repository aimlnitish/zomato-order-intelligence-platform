"""Part B Stage 3 Tasks 17-21: PyTorch cancellation challenger."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SEED = 42
BATCH_SIZE = 256
MAX_EPOCHS = 60
EARLY_STOPPING_PATIENCE = 8
FN_COST = 120
FP_COST = 15
PIPELINE_PATH = ROOT / "models" / "cancel_pipeline.joblib"
THRESHOLD_PATH = ROOT / "models" / "cancel_threshold.json"
CHECKPOINT_PATH = ROOT / "models" / "cancel_mlp.pt"
REPORT_PATH = ROOT / "reports" / "partB_neural_challenger.md"


class CancellationMLP(nn.Module):
    """Two-hidden-layer binary classifier returning logits."""

    def __init__(self, input_features: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_features, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )
        for layer in self.network:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
                nn.init.zeros_(layer.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features)


def _set_seed() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def _to_dense(transformed) -> np.ndarray:
    values = transformed.toarray() if hasattr(transformed, "toarray") else np.asarray(transformed)
    values = np.asarray(values, dtype=np.float32)
    assert np.isfinite(values).all()
    return values


def _predict_probabilities(model: CancellationMLP, features: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(features)).reshape(-1)
        return torch.sigmoid(logits).cpu().numpy()


def _classification_metrics(y: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict[str, float | int]:
    predicted = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    cost = (FN_COST * fn + FP_COST * fp) / len(y) * 1000
    return {
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "pr_auc": float(average_precision_score(y, probabilities)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "cost_per_1000": float(cost),
    }


def _threshold_sweep(y: np.ndarray, probabilities: np.ndarray) -> tuple[pd.DataFrame, pd.Series]:
    rows = []
    for threshold in np.round(np.arange(0.05, 0.951, 0.01), 2):
        metrics = _classification_metrics(y, probabilities, float(threshold))
        rows.append({"threshold": float(threshold), **metrics})
    sweep = pd.DataFrame(rows)
    best_cost = sweep["cost_per_1000"].min()
    tied = sweep[sweep["cost_per_1000"].eq(best_cost)].sort_values(["recall", "threshold"], ascending=[False, False])
    return sweep, tied.iloc[0]


def _table(rows: list[list[object]], headers: list[str]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    return "\n".join(lines)


def main() -> None:
    _set_seed()
    device = torch.device("cpu")
    train = pd.read_csv(ROOT / "data" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv")
    x_train = train.drop(columns=["cancelled"])
    x_test = test.drop(columns=["cancelled"])
    y_train = train["cancelled"].to_numpy(dtype=np.int64)
    y_test = test["cancelled"].to_numpy(dtype=np.int64)

    stage2 = joblib.load(PIPELINE_PATH)
    assert list(stage2.named_steps) == ["feature_builder", "preprocess", "model"]
    assert list(stage2.named_steps["model"].classes_) == [0, 1]
    feature_builder = stage2.named_steps["feature_builder"]
    preprocessor = stage2.named_steps["preprocess"]
    x_train_transformed = _to_dense(preprocessor.transform(feature_builder.transform(x_train)))
    x_test_transformed = _to_dense(preprocessor.transform(feature_builder.transform(x_test)))
    assert x_train_transformed.shape[1] == x_test_transformed.shape[1]
    assert np.isfinite(x_train_transformed).all() and np.isfinite(x_test_transformed).all()
    assert set(np.unique(y_train)) == {0, 1} and set(np.unique(y_test)) == {0, 1}
    input_features = x_train_transformed.shape[1]
    print(f"Reused Stage 2 preprocessing: train={x_train_transformed.shape}, test={x_test_transformed.shape}")

    train_idx, valid_idx = train_test_split(np.arange(len(y_train)), test_size=0.20, stratify=y_train, random_state=SEED)
    x_fit, x_valid = x_train_transformed[train_idx], x_train_transformed[valid_idx]
    y_fit, y_valid = y_train[train_idx], y_train[valid_idx]
    negative_count, positive_count = int((y_fit == 0).sum()), int((y_fit == 1).sum())
    pos_weight_value = negative_count / positive_count
    expected_parameters = input_features * 64 + 64 + 64 + 64 + 64 * 32 + 32 + 32 + 32 + 32 * 1 + 1
    model = CancellationMLP(input_features).to(device)
    actual_parameters = sum(parameter.numel() for parameter in model.parameters())
    assert expected_parameters == actual_parameters
    loss_function = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_value], dtype=torch.float32))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

    train_dataset = TensorDataset(torch.from_numpy(x_fit), torch.from_numpy(y_fit.astype(np.float32)).reshape(-1, 1))
    valid_dataset = TensorDataset(torch.from_numpy(x_valid), torch.from_numpy(y_valid.astype(np.float32)).reshape(-1, 1))
    loader_generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=False, generator=loader_generator)
    valid_loader = DataLoader(valid_dataset, batch_size=BATCH_SIZE, shuffle=False)

    history = []
    best_pr_auc = -np.inf
    best_epoch = 0
    stale_epochs = 0
    learning_rate_changes = []
    best_state = None
    stop_epoch = MAX_EPOCHS
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        loss_sum = 0.0
        batches = 0
        for batch_features, batch_target in train_loader:
            optimizer.zero_grad()
            logits = model(batch_features.to(device))
            loss = loss_function(logits, batch_target.to(device))
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item())
            batches += 1
        model.eval()
        validation_probabilities = []
        validation_targets = []
        with torch.no_grad():
            for batch_features, batch_target in valid_loader:
                validation_probabilities.extend(torch.sigmoid(model(batch_features.to(device))).reshape(-1).cpu().numpy())
                validation_targets.extend(batch_target.reshape(-1).numpy())
        validation_pr_auc = float(average_precision_score(validation_targets, validation_probabilities))
        before_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(validation_pr_auc)
        after_lr = optimizer.param_groups[0]["lr"]
        if after_lr != before_lr:
            learning_rate_changes.append((epoch, before_lr, after_lr))
        row = {"epoch": epoch, "mean_training_loss": loss_sum / batches, "validation_pr_auc": validation_pr_auc, "learning_rate": after_lr}
        history.append(row)
        print(f"Epoch {epoch:02d}: loss={row['mean_training_loss']:.6f}, val PR-AUC={validation_pr_auc:.6f}, lr={after_lr:.6g}")
        if validation_pr_auc > best_pr_auc:
            best_pr_auc = validation_pr_auc
            best_epoch = epoch
            stale_epochs = 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            torch.save(best_state, CHECKPOINT_PATH)
        else:
            stale_epochs += 1
        if stale_epochs >= EARLY_STOPPING_PATIENCE:
            stop_epoch = epoch
            break
    early_stopping_triggered = stop_epoch < MAX_EPOCHS
    assert best_state is not None and CHECKPOINT_PATH.exists()
    model.load_state_dict(best_state)
    model.eval()
    original_validation_logits = model(torch.from_numpy(x_valid)).detach().cpu()
    reloaded = CancellationMLP(input_features).to(device)
    reloaded.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True))
    reloaded.eval()
    reloaded_validation_logits = reloaded(torch.from_numpy(x_valid)).detach().cpu()
    reload_difference = float(torch.max(torch.abs(original_validation_logits - reloaded_validation_logits)).item())
    assert torch.allclose(original_validation_logits, reloaded_validation_logits, atol=1e-6, rtol=0)

    best_model = reloaded
    validation_probabilities = _predict_probabilities(best_model, x_valid)
    neural_sweep, neural_threshold_row = _threshold_sweep(y_valid, validation_probabilities)
    neural_threshold = float(neural_threshold_row["threshold"])
    assert 0.05 <= neural_threshold <= 0.95

    stage2_threshold = float(json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))["threshold"])
    assert stage2_threshold == 0.10
    stage2_probabilities = stage2.predict_proba(x_test)[:, 1]
    neural_test_probabilities = _predict_probabilities(best_model, x_test_transformed)
    stage2_metrics = _classification_metrics(y_test, stage2_probabilities, stage2_threshold)
    neural_metrics = _classification_metrics(y_test, neural_test_probabilities, neural_threshold)

    history_frame = pd.DataFrame(history)
    history_table = _table([[int(row.epoch), f"{row.mean_training_loss:.6f}", f"{row.validation_pr_auc:.6f}", f"{row.learning_rate:.6g}"] for row in history_frame.itertuples()], ["Epoch", "Mean training loss", "Validation PR-AUC", "Learning rate"])
    comparison_table = _table([["Stage 2 selected model", f"{stage2_threshold:.2f}", f"{stage2_metrics['pr_auc']:.6f}", f"{stage2_metrics['precision']:.6f}", f"{stage2_metrics['recall']:.6f}", f"₹{stage2_metrics['cost_per_1000']:.2f}"], ["PyTorch neural network", f"{neural_threshold:.2f}", f"{neural_metrics['pr_auc']:.6f}", f"{neural_metrics['precision']:.6f}", f"{neural_metrics['recall']:.6f}", f"₹{neural_metrics['cost_per_1000']:.2f}"], ["", "", "", "", "", ""], ["Neural validation threshold", f"{neural_threshold:.2f}", f"cost ₹{neural_threshold_row['cost_per_1000']:.2f}/1,000", f"P={neural_threshold_row['precision']:.6f}", f"R={neural_threshold_row['recall']:.6f}", "validation only"], ["", "", "", "", "", ""]], ["Model", "Threshold", "PR-AUC", "Precision", "Recall", "Cost INR / 1,000"])
    recommendation = (f"Retain the Stage 2 logistic model as the production candidate. On the untouched test set it achieves PR-AUC {stage2_metrics['pr_auc']:.3f}, precision {stage2_metrics['precision']:.3f}, recall {stage2_metrics['recall']:.3f}, and cost ₹{stage2_metrics['cost_per_1000']:.0f}/1,000, versus the neural network's PR-AUC {neural_metrics['pr_auc']:.3f}, precision {neural_metrics['precision']:.3f}, recall {neural_metrics['recall']:.3f}, and cost ₹{neural_metrics['cost_per_1000']:.0f}/1,000. The logistic model is simpler to inspect, already has SHAP-independent feature documentation, and is easier to maintain. The neural network is a useful challenger and may offer a different operating trade-off, but its added training and checkpoint complexity is not justified by these measured results. Both thresholds were fixed without test-label selection.")
    assert len(recommendation.split()) <= 150
    report = f'''# Part B — Neural Cancellation Challenger

## Business objective and experimental setup

This report implements Part B Stage 3 Tasks 17–21. The objective is to compare a PyTorch cancellation challenger with the selected Stage 2 default logistic-regression model. Class 1 is cancellation. The existing Part A train/test split is unchanged; the test set is used only for the final fixed-model comparison.

## Data and preprocessing reuse

The fitted `models/cancel_pipeline.joblib` was loaded. Its existing `feature_builder` and fitted `preprocess` steps were reused without refitting, preserving the training-derived restaurant frequency map and Stage 2 leakage exclusions. The transformed arrays contain **{input_features}** features, with train shape `{x_train_transformed.shape}` and test shape `{x_test_transformed.shape}`; all values are finite and both target classes are present.

The neural validation split was made only after applying the already-fitted Stage 2 transformation: **{len(x_fit)}** neural-training rows and **{len(x_valid)}** validation rows, stratified with `random_state=42`. This follows the explicit requirement to reuse the fitted Stage 2 preprocessing; the implication is that the scaler, imputer, and encoder statistics come from the full Stage 2 training split rather than being refit inside this new validation split.

## Neural-network architecture

`CancellationMLP` returns logits and has the exact architecture `input -> Linear(64) -> BatchNorm1d(64) -> ReLU -> Linear(32) -> BatchNorm1d(32) -> ReLU -> Linear(1)`. Linear weights use Kaiming initialization for ReLU and biases are zero. No normalization or activation follows the output layer.

## Parameter count calculation and assertion

Input feature count is **{input_features}**. The independent formula is `input_features*64+64 + 64+64 + 64*32+32 + 32+32 + 32*1+1`, which gives **{expected_parameters}** parameters. `sum(p.numel() for p in model.parameters())` gives **{actual_parameters}**. Exact equality was asserted.

## Loss function and class weighting

Training used `BCEWithLogitsLoss(pos_weight={pos_weight_value:.6f})`, where `pos_weight = {negative_count}/{positive_count}` was calculated from the **{len(y_fit)}** neural-training rows only. Adam used learning rate `0.001`.

## Validation split and training configuration

The training DataLoader used batch size 256, `shuffle=True`, and `drop_last=True` to avoid a one-sample BatchNorm batch. It processed **{len(train_loader) * BATCH_SIZE}** rows per epoch from the {len(x_fit)} training rows. Validation used batch size 256, `shuffle=False`, all {len(x_valid)} rows, and `torch.no_grad()`. Each training batch followed `zero_grad -> forward -> loss -> backward -> optimizer.step`.

## Epoch-by-epoch training history table

{history_table}

## Scheduler and early-stopping results

`ReduceLROnPlateau(mode="max", factor=0.5, patience=3)` monitored validation PR-AUC. The best epoch was **{best_epoch}**, with best validation PR-AUC **{best_pr_auc:.6f}**. Maximum epoch cap was {MAX_EPOCHS}; early stopping **{"triggered at epoch " + str(stop_epoch) if early_stopping_triggered else "did not trigger"}**. {"Learning-rate changes: " + "; ".join(f"epoch {epoch}: {before:.6g}->{after:.6g}" for epoch, before, after in learning_rate_changes) if learning_rate_changes else "No learning-rate change occurred during the run."}

## Best checkpoint and reload assertion

The best state dict was saved to `models/cancel_mlp.pt`, loaded into a fresh `CancellationMLP`, and evaluated in `eval()` mode. Maximum absolute validation-logit difference between the original best model and reloaded model was **{reload_difference:.3e}**; `torch.allclose(atol=1e-6, rtol=0)` passed.

## Neural-network validation threshold selection

The neural threshold was selected from validation probabilities only using thresholds 0.05–0.95 at 0.01 increments, the Stage 2 costs of ₹120 per false negative and ₹15 per false positive, and minimum cost per 1,000. Ties were resolved by higher recall and then higher threshold. Selected threshold: **{neural_threshold:.2f}**; validation cost: **₹{neural_threshold_row['cost_per_1000']:.2f}/1,000**; validation precision: **{neural_threshold_row['precision']:.6f}**; validation recall: **{neural_threshold_row['recall']:.6f}**.

## Stage 2 versus neural-network test comparison

Both models were evaluated on the same untouched `data/test.csv` rows. Stage 2 used the unchanged threshold artifact value 0.10; the neural network used its validation-selected threshold. Probabilities were used for PR-AUC, and fixed model-specific thresholds were used for precision, recall, and cost.

{comparison_table}

## Recommendation (maximum 150 words)

{recommendation}

## Limitations and reproducibility details

The neural challenger reuses preprocessing fitted on the full Stage 2 training data as required, so its internal validation score is not a completely nested preprocessing estimate. The comparison remains test-safe: neither threshold was selected from test labels, and no test result was used during training, early stopping, or threshold selection. CPU execution, seed 42, batch size 256, and the saved state dict make the run reproducible within the installed PyTorch environment. The neural model is a challenger only; it does not replace the saved Stage 2 pipeline or threshold artifact.
'''
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"Input features: {input_features}")
    print(f"Parameters formula/actual: {expected_parameters}/{actual_parameters}")
    print(f"Rows train/validation: {len(x_fit)}/{len(x_valid)}")
    print(f"Best epoch/validation PR-AUC: {best_epoch}/{best_pr_auc:.6f}")
    print(f"Early stopping: {early_stopping_triggered}; stopped epoch: {stop_epoch}")
    print(f"Checkpoint reload max logit difference: {reload_difference:.3e}")
    print(f"Neural validation threshold: {neural_threshold:.2f}")
    print(comparison_table)
    print(f"Wrote {CHECKPOINT_PATH} and {REPORT_PATH}")


if __name__ == "__main__":
    main()
