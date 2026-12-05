# 01. Next-Day Minimum Temperature Forecasting in Melbourne Using Multiple Linear Regression with Seasonal Features

重回帰と季節周期特徴量によるメルボルン翌日最低気温予測

## Overview
Predicts Melbourne's next-day daily minimum temperature (°C) from the previous three days' minimum temperatures and cyclical seasonal features, implemented with batch gradient descent in pure NumPy and evaluated strictly out-of-time.

## Dataset & Chronological Split
- **Source**: Daily Minimum Temperatures in Melbourne (1981–1990), Australian Bureau of Meteorology / Time Series Data Library ([CSV](https://raw.githubusercontent.com/jbrownlee/Datasets/master/daily-min-temperatures.csv)).
- **Preprocessing**: Split chronologically first, then constructed 4-day consecutive windows (`temp_lag_1d_c`, `temp_lag_2d_c`, `temp_lag_3d_c` → `target_temp_c`), skipping windows spanning missing dates (`1984-12-31`, `1988-12-31`).
- **Splits**:
  - `train.csv`: 1981–1986 (**2,184** samples)
  - `validation.csv`: 1987–1988 (**727** samples)
  - `test.csv`: 1989–1990 (**727** samples, held out for final evaluation)

## Models & Verified Results (`CompareTwoVersion.py`)
Standardization (Z-score) in V2 is computed using `train.csv` statistics only.

| Model | Features | Val MSE (RMSE) | Test MSE (RMSE) | Test MSE vs. V0 |
| :--- | :--- | :---: | :---: | :---: |
| **V0 (Persistence)** | `temp_lag_1d_c` | 7.4132 (2.72 °C) | 6.1654 (2.48 °C) | — |
| **V1 (3-Day Lag MLR)** | 3-day lags (NumPy GD) | 6.4464 (2.54 °C) | 5.3860 (2.32 °C) | -12.6% |
| **V2 (Seasonal MLR)** | 3-day lags + $\sin/\cos(\text{DOY})$ + Z-score | **5.6686 (2.38 °C)** | **4.6997 (2.17 °C)** | **-23.8%** |

## How to Run
```bash
python CompareTwoVersion.py
```
