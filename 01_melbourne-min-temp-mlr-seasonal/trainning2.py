import numpy as np
import pandas as pd

# 1. 读取训练集和验证集
train_df = pd.read_csv("train.csv")
val_df = pd.read_csv("validation.csv")


# 2. 特征工程：把原始表格扩充为 5 列特征矩阵
def make_features(df):
    lag1 = df["temp_lag_1d_c"].to_numpy()
    lag2 = df["temp_lag_2d_c"].to_numpy()
    lag3 = df["temp_lag_3d_c"].to_numpy()

    # 从日期中提取“一年中的第几天”(1 ~ 365)，并用 sin/cos 编码成连续的季节周期
    day_of_year = pd.to_datetime(df["target_date"]).dt.day_of_year.to_numpy()
    sin_season = np.sin(2 * np.pi * day_of_year / 365.25)
    cos_season = np.cos(2 * np.pi * day_of_year / 365.25)

    # 按列拼成形状为 (样本数, 5) 的特征矩阵
    return np.column_stack([lag1, lag2, lag3, sin_season, cos_season])


X_train_raw = make_features(train_df)
y_train = train_df["target_temp_c"].to_numpy()

X_val_raw = make_features(val_df)
y_val = val_df["target_temp_c"].to_numpy()

# 3. Z-score 特征标准化：(x - 均值) / 标准差
# 注意：只能用训练集算出来的 mu 和 sigma 去缩放验证集，防止“偷看”未来数据（数据泄漏）
mu = X_train_raw.mean(axis=0)
sigma = X_train_raw.std(axis=0)

X_train = (X_train_raw - mu) / sigma
X_val = (X_val_raw - mu) / sigma

# 4. 初始化参数与超参数
w = np.zeros(X_train.shape[1])  # 5 个特征对应 5 个权重
b = 0.0
lr = 0.05                       # 标准化之后所有特征尺度统一，学习率可以放心放大 50 倍
m = len(y_train)

# 5. 批量梯度下降训练循环
for epoch in range(2000):
    y_hat = X_train @ w + b              # 前向预测
    err = y_hat - y_train                # 计算误差向量

    dw = (2 / m) * (X_train.T @ err)     # 计算 5 个权重的偏导数
    db = (2 / m) * np.sum(err)           # 计算偏置 b 的偏导数

    w = w - lr * dw                      # 同步更新权重
    b = b - lr * db                      # 同步更新偏置

    if epoch % 500 == 0:
        train_mse = np.mean(err ** 2)
        print(f"第 {epoch:4d} 轮 | 训练集 MSE: {train_mse:.4f}")

# 6. 验证集评估
val_mse = np.mean((X_val @ w + b - y_val) ** 2)
print("-" * 40)
print("V2 学到的权重 w:", np.round(w, 4))
print("V2 学到的偏置 b:", round(b, 4))
print(f"V2 验证集 MSE: {val_mse:.4f}")