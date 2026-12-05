import numpy as np
import pandas as pd

# 1. 读取全部三份数据集
train_df = pd.read_csv("train.csv")
val_df = pd.read_csv("validation.csv")
test_df = pd.read_csv("test.csv")

y_train = train_df["target_temp_c"].to_numpy()
y_val = val_df["target_temp_c"].to_numpy()
y_test = test_df["target_temp_c"].to_numpy()

# ================= V0：持续性基准线 =================
v0_val_mse = np.mean((val_df["temp_lag_1d_c"].to_numpy() - y_val) ** 2)
v0_test_mse = np.mean((test_df["temp_lag_1d_c"].to_numpy() - y_test) ** 2)

# ================= V1：3 天滞后线性回归 =================
cols_v1 = ["temp_lag_1d_c", "temp_lag_2d_c", "temp_lag_3d_c"]
X1_train = train_df[cols_v1].to_numpy()
X1_val = val_df[cols_v1].to_numpy()
X1_test = test_df[cols_v1].to_numpy()

w1 = np.zeros(3)
b1 = 0.0
m = len(y_train)

for _ in range(5000):
    err = (X1_train @ w1 + b1) - y_train
    w1 -= 0.001 * (2 / m) * (X1_train.T @ err)
    b1 -= 0.001 * (2 / m) * np.sum(err)

v1_val_mse = np.mean((X1_val @ w1 + b1 - y_val) ** 2)
v1_test_mse = np.mean((X1_test @ w1 + b1 - y_test) ** 2)

# ================= V2：加入季节周期 + 特征标准化 =================
def make_features_v2(df):
    lag1 = df["temp_lag_1d_c"].to_numpy()
    lag2 = df["temp_lag_2d_c"].to_numpy()
    lag3 = df["temp_lag_3d_c"].to_numpy()
    doy = pd.to_datetime(df["target_date"]).dt.day_of_year.to_numpy()
    sin_s = np.sin(2 * np.pi * doy / 365.25)
    cos_s = np.cos(2 * np.pi * doy / 365.25)
    return np.column_stack([lag1, lag2, lag3, sin_s, cos_s])

X2_train_raw = make_features_v2(train_df)
X2_val_raw = make_features_v2(val_df)
X2_test_raw = make_features_v2(test_df)

# 严格使用训练集的均值和标准差进行缩放
mu = X2_train_raw.mean(axis=0)
sigma = X2_train_raw.std(axis=0)

X2_train = (X2_train_raw - mu) / sigma
X2_val = (X2_val_raw - mu) / sigma
X2_test = (X2_test_raw - mu) / sigma

w2 = np.zeros(X2_train.shape[1])
b2 = 0.0

for _ in range(2000):
    err = (X2_train @ w2 + b2) - y_train
    w2 -= 0.05 * (2 / m) * (X2_train.T @ err)
    b2 -= 0.05 * (2 / m) * np.sum(err)

v2_val_mse = np.mean((X2_val @ w2 + b2 - y_val) ** 2)
v2_test_mse = np.mean((X2_test @ w2 + b2 - y_test) ** 2)

# ================= 打印最终战报 =================
print(f"V0 基准线 | 验证集 MSE: {v0_val_mse:.4f} | 测试集 MSE: {v0_test_mse:.4f}")
print(f"V1 模型   | 验证集 MSE: {v1_val_mse:.4f} | 测试集 MSE: {v1_test_mse:.4f}")
print(f"V2 模型   | 验证集 MSE: {v2_val_mse:.4f} | 测试集 MSE: {v2_test_mse:.4f}")

# ================= 实战推理函数（Deployment） =================
def predict_next_day(target_date_str, lag1, lag2, lag3):
    doy = pd.to_datetime(target_date_str).day_of_year
    x_raw = np.array([
        lag1, lag2, lag3,
        np.sin(2 * np.pi * doy / 365.25),
        np.cos(2 * np.pi * doy / 365.25)
    ])
    x_norm = (x_raw - mu) / sigma
    return float(x_norm @ w2 + b2)

sample_pred = predict_next_day("1990-07-15", lag1=6.5, lag2=7.2, lag3=8.0)
print(f"\n示例推理 -> 预测 1990-07-15 最低气温: {sample_pred:.2f} °C")