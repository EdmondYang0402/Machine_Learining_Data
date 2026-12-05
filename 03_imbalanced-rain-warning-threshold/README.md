# 03. Next-Day Precipitation Occurrence Forecasting and High-Recall Warning Threshold Optimization on Imbalanced Meteorological Tabular Data

不均衡な気象テーブルデータを用いた翌日降水予測と高再現率警報閾値の最適化

## Overview
Forecasts next-day rain occurrence (`RainTomorrow`) on imbalanced Australian meteorological tabular data (~21.2% positive rate) under strict chronological splitting and leakage-free preprocessing, progressing from simple baselines (V0) to Logistic Regression with threshold scanning (V1) and a PyTorch MLP (V2).

## Dataset & Chronological Split
- **Source**: Kaggle *Rain in Australia* (`weatherAUS.csv`, 145,460 raw rows × 23 columns; 3,267 rows with missing target dropped → **142,193** rows).
  - Download `weatherAUS.csv` from Kaggle and place it in this directory before running.
- **Strict Out-of-Time Split** (zero shuffling):
  - `train_df` (`Date < 2015-01-01`): **98,988** rows (`2007-11-01` – `2014-12-31`)
  - `val_df` (`2015-01-01 <= Date <= 2015-12-31`): **17,231** rows (positive rate **21.17%**, 3,648 rainy days)
  - `test_df` (`Date >= 2016-01-01`): **25,974** rows (**sealed** until final model/threshold selection)
- **Leakage-Free Preprocessing**: Median imputation + `StandardScaler` (numeric) and mode imputation + `OneHotEncoder` (categorical) plus cyclical `Month_sin / Month_cos` (117 features total), fit **only on `train_df`**.

## Verified Results (Validation Set: 2015, N = 17,231)

| Model (Threshold) | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Confusion (TP / FP / FN / TN) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **V0-Dummy (All 0)** | 0.7883 | 0.0000 | 0.0000 | 0.0000 | — | — | 0 / 0 / 3,648 / 13,583 |
| **V0-Persistence (`RainToday`)** | 0.7719 | 0.4609 | 0.4553 | 0.4581 | — | — | 1,661 / 1,943 / 1,987 / 11,640 |
| **V1 LogReg (Default 0.50)** | 0.8518 | 0.7443 | 0.4572 | 0.5665 | 0.8717 | 0.6920 | 1,668 / 573 / 1,980 / 13,010 |
| **V1 LogReg (Max F1 @ 0.30)** | 0.8384 | 0.6115 | 0.6486 | 0.6295 | 0.8717 | 0.6920 | 2,366 / 1,503 / 1,282 / 12,080 |
| **V1 LogReg (`Recall>=0.80` @ 0.15)** | 0.7619 | 0.4647 | **0.8196** | 0.5931 | 0.8717 | 0.6920 | 2,990 / 3,444 / 658 / 10,139 |
| **V2 PyTorch MLP (Default 0.50)** | 0.8665 | 0.7569 | 0.5444 | 0.6333 | **0.8959** | **0.7431** | 1,986 / 638 / 1,662 / 12,945 |
| **V2 PyTorch MLP (Max F1 @ 0.30)** | 0.8507 | 0.6308 | 0.7105 | **0.6683** | **0.8959** | **0.7431** | 2,592 / 1,517 / 1,056 / 12,066 |
| **V2 PyTorch MLP (`Recall>=0.80` @ 0.20)** | 0.8171 | **0.5463** | **0.8021** | **0.6499** | **0.8959** | **0.7431** | 2,926 / 2,430 / 722 / 11,153 |

### Key Takeaway
Moving from linear V1 to nonlinear V2 (`RainMLP`: `117 -> 128 -> 64 -> 1` with `BatchNorm1d`, `ReLU`, `Dropout(0.2)`, `BCEWithLogitsLoss`, Adam) improved PR-AUC from `0.6920` to `0.7431`, cutting false alarms (FP) by **29%** (`3,444 → 2,430`) under the same `Recall >= 0.80` warning requirement.

## Visuals
- `v1_threshold_curve.png` — Precision / Recall / F1 vs. classification threshold (V1)
- `v2_learning_curve.png` — Train vs. Validation loss curve (V2 PyTorch MLP)

## How to Run
```bash
python v0_baseline.py
python v1_logreg.py
python v2_pytorch_mlp.py
```
