# Machine Learning Portfolio — Yucheng Yang (楊 雨成 / ヨウ・ウセイ)

Personal machine learning & time-series / imbalanced-data modeling projects built with Python, NumPy, scikit-learn, and PyTorch.

Across all projects, the core engineering principles are:
1. **Strict leakage prevention**: All imputers, scalers, and encoders are fit exclusively on the training set.
2. **Chronological out-of-time evaluation**: Time-series datasets are split strictly by date (never shuffled randomly).
3. **Baseline-driven iteration**: Every model is benchmarked against simple baselines (Persistence / All-0 Dummy / Linear models) with clear error and confusion-matrix analysis.

## Projects

| # | Directory | Topic | Status | Key Result (Verified) |
| :--- | :--- | :--- | :---: | :--- |
| 01 | [`01_melbourne-min-temp-mlr-seasonal`](./01_melbourne-min-temp-mlr-seasonal/) | Next-Day Minimum Temperature Forecasting in Melbourne (MLR + Seasonal Features) | Completed | Test MSE **4.6997** (RMSE 2.17 °C; **-23.8%** vs. Persistence baseline 6.1654) |
| 02 | [`02_mnist-numpy-mlp-classification`](./02_mnist-numpy-mlp-classification/) | From-Scratch NumPy MLP & PyTorch MLP for MNIST Digit Classification | In Progress (Val) | Pure NumPy MLP Val Acc **97.88%** (Loss 0.0770) vs. PyTorch MLP **97.60%** |
| 03 | [`03_imbalanced-rain-warning-threshold`](./03_imbalanced-rain-warning-threshold/) | Imbalanced Next-Day Precipitation Forecasting & High-Recall Warning Threshold Optimization | In Progress (Val) | V2 PyTorch MLP **ROC-AUC 0.8959 / PR-AUC 0.7431**; at `Recall >= 0.80`, FP reduced **-29%** vs. LogReg |

> Note: Projects 02 and 03 are currently in the validation / model-selection phase; their test sets remain strictly sealed until final model selection is complete.
