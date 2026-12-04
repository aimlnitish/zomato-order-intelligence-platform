# Part B — Neural Cancellation Challenger

## Business objective and experimental setup

This report implements Part B Stage 3 Tasks 17–21. The objective is to compare a PyTorch cancellation challenger with the selected Stage 2 default logistic-regression model. Class 1 is cancellation. The existing Part A train/test split is unchanged; the test set is used only for the final fixed-model comparison.

## Data and preprocessing reuse

The fitted `models/cancel_pipeline.joblib` was loaded. Its existing `feature_builder` and fitted `preprocess` steps were reused without refitting, preserving the training-derived restaurant frequency map and Stage 2 leakage exclusions. The transformed arrays contain **30** features, with train shape `(9568, 30)` and test shape `(2392, 30)`; all values are finite and both target classes are present.

The neural validation split was made only after applying the already-fitted Stage 2 transformation: **7654** neural-training rows and **1914** validation rows, stratified with `random_state=42`. This follows the explicit requirement to reuse the fitted Stage 2 preprocessing; the implication is that the scaler, imputer, and encoder statistics come from the full Stage 2 training split rather than being refit inside this new validation split.

## Neural-network architecture

`CancellationMLP` returns logits and has the exact architecture `input -> Linear(64) -> BatchNorm1d(64) -> ReLU -> Linear(32) -> BatchNorm1d(32) -> ReLU -> Linear(1)`. Linear weights use Kaiming initialization for ReLU and biases are zero. No normalization or activation follows the output layer.

## Parameter count calculation and assertion

Input feature count is **30**. The independent formula is `input_features*64+64 + 64+64 + 64*32+32 + 32+32 + 32*1+1`, which gives **4289** parameters. `sum(p.numel() for p in model.parameters())` gives **4289**. Exact equality was asserted.

## Loss function and class weighting

Training used `BCEWithLogitsLoss(pos_weight=14.277445)`, where `pos_weight = 7153/501` was calculated from the **7654** neural-training rows only. Adam used learning rate `0.001`.

## Validation split and training configuration

The training DataLoader used batch size 256, `shuffle=True`, and `drop_last=True` to avoid a one-sample BatchNorm batch. It processed **7680** rows per epoch from the 7654 training rows. Validation used batch size 256, `shuffle=False`, all 1914 rows, and `torch.no_grad()`. Each training batch followed `zero_grad -> forward -> loss -> backward -> optimizer.step`.

## Epoch-by-epoch training history table

| Epoch | Mean training loss | Validation PR-AUC | Learning rate |
| --- | --- | --- | --- |
| 1 | 1.343267 | 0.123984 | 0.001 |
| 2 | 1.196488 | 0.166626 | 0.001 |
| 3 | 1.142847 | 0.174518 | 0.001 |
| 4 | 1.113027 | 0.190265 | 0.001 |
| 5 | 1.082368 | 0.188477 | 0.001 |
| 6 | 1.064827 | 0.202374 | 0.001 |
| 7 | 1.048848 | 0.203247 | 0.001 |
| 8 | 1.030381 | 0.212802 | 0.001 |
| 9 | 1.015900 | 0.208169 | 0.001 |
| 10 | 1.000086 | 0.210731 | 0.001 |
| 11 | 0.993504 | 0.203071 | 0.001 |
| 12 | 0.976847 | 0.198600 | 0.0005 |
| 13 | 0.960190 | 0.207721 | 0.0005 |
| 14 | 0.950585 | 0.206069 | 0.0005 |
| 15 | 0.946398 | 0.199623 | 0.0005 |
| 16 | 0.941971 | 0.197808 | 0.00025 |

## Scheduler and early-stopping results

`ReduceLROnPlateau(mode="max", factor=0.5, patience=3)` monitored validation PR-AUC. The best epoch was **8**, with best validation PR-AUC **0.212802**. Maximum epoch cap was 60; early stopping **triggered at epoch 16**. Learning-rate changes: epoch 12: 0.001->0.0005; epoch 16: 0.0005->0.00025

## Best checkpoint and reload assertion

The best state dict was saved to `models/cancel_mlp.pt`, loaded into a fresh `CancellationMLP`, and evaluated in `eval()` mode. Maximum absolute validation-logit difference between the original best model and reloaded model was **0.000e+00**; `torch.allclose(atol=1e-6, rtol=0)` passed.

## Neural-network validation threshold selection

The neural threshold was selected from validation probabilities only using thresholds 0.05–0.95 at 0.01 increments, the Stage 2 costs of ₹120 per false negative and ₹15 per false positive, and minimum cost per 1,000. Ties were resolved by higher recall and then higher threshold. Selected threshold: **0.72**; validation cost: **₹6081.50/1,000**; validation precision: **0.263804**; validation recall: **0.344000**.

## Stage 2 versus neural-network test comparison

Both models were evaluated on the same untouched `data/test.csv` rows. Stage 2 used the unchanged threshold artifact value 0.10; the neural network used its validation-selected threshold. Probabilities were used for PR-AUC, and fixed model-specific thresholds were used for precision, recall, and cost.

| Model | Threshold | PR-AUC | Precision | Recall | Cost INR / 1,000 |
| --- | --- | --- | --- | --- | --- |
| Stage 2 selected model | 0.10 | 0.247160 | 0.192575 | 0.528662 | ₹5894.65 |
| PyTorch neural network | 0.72 | 0.242167 | 0.230088 | 0.331210 | ₹6358.70 |
|  |  |  |  |  |  |
| Neural validation threshold | 0.72 | cost ₹6081.50/1,000 | P=0.263804 | R=0.344000 | validation only |
|  |  |  |  |  |  |

## Recommendation (maximum 150 words)

Retain the Stage 2 logistic model as the production candidate. On the untouched test set it achieves PR-AUC 0.247, precision 0.193, recall 0.529, and cost ₹5895/1,000, versus the neural network's PR-AUC 0.242, precision 0.230, recall 0.331, and cost ₹6359/1,000. The logistic model is simpler to inspect, already has SHAP-independent feature documentation, and is easier to maintain. The neural network is a useful challenger and may offer a different operating trade-off, but its added training and checkpoint complexity is not justified by these measured results. Both thresholds were fixed without test-label selection.

## Limitations and reproducibility details

The neural challenger reuses preprocessing fitted on the full Stage 2 training data as required, so its internal validation score is not a completely nested preprocessing estimate. The comparison remains test-safe: neither threshold was selected from test labels, and no test result was used during training, early stopping, or threshold selection. CPU execution, seed 42, batch size 256, and the saved state dict make the run reproducible within the installed PyTorch environment. The neural model is a challenger only; it does not replace the saved Stage 2 pipeline or threshold artifact.
