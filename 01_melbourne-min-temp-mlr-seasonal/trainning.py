import numpy as np
import pandas as pd

# # 1. 读取你的数据文件（把引号里的文件名改成你实际的 csv 文件名）
# df = pd.read_csv("train.csv");
#
# # 2. 打印前 5 行和总行数，确认数据读进来了
# print(df.head())
# print("总形状:", df.shape)

import numpy as np
import pandas as pd

# 1. 读取数据（已写好）
train_df = pd.read_csv("train.csv")
val_df = pd.read_csv("validation.csv")

X_train = train_df[["temp_lag_1d_c", "temp_lag_2d_c", "temp_lag_3d_c"]].to_numpy()



y_train = train_df["target_temp_c"].to_numpy()


X_val = val_df[["temp_lag_1d_c", "temp_lag_2d_c", "temp_lag_3d_c"]].to_numpy()
y_val = val_df["target_temp_c"].to_numpy()

print("训练集形状:", X_train.shape, y_train.shape)
print("验证集形状:", X_val.shape, y_val.shape)


y_pred_base = X_val[:, 0]

base_mse = np.mean((y_pred_base - y_val) ** 2)

print("验证集基准 MSE:", base_mse)

# 3. 初始化参数与超参数（已写好）
w = np.zeros(3)       # [w1, w2, w3] 初始全为 0
b = 0.0               # 偏置 b 初始为 0
lr = 0.001            # 学习率 alpha（注意：原始气温在 10~20 之间，lr 不能太大否则会梯度爆炸）
m = len(y_train)      # 训练样本总数 2184

# 4. 梯度下降训练循环
for epoch in range(5000):
    # 【填空 1】：前向预测 y_hat = X_train @ w + b
    y_hat = X_train @ w + b

    # 计算误差向量（已写好）
    err = y_hat - y_train

    # 【填空 2】：计算 w 的梯度 dw = (2 / m) * (X_train.T @ err)
    dw = (2 / m) * (X_train.T @ err)

    # 【填空 3】：计算 b 的梯度 db = (2 / m) * np.sum(err)
    db = (2 / m) * np.sum(err)

    # 【填空 4】：同步更新 w 和 b（公式：参数 = 参数 - 学习率 * 梯度）
    w = w-lr*dw
    b = b-lr*db

    # 每 1000 轮打印一次训练集 MSE，亲眼看着损失往下掉
    if epoch % 1000 == 0:
        train_mse = np.mean(err ** 2)
        print(f"第 {epoch} 轮 | 训练集 MSE: {train_mse:.4f}")

# 5. 上考场验收：用训好的 w, b 在验证集上算 MSE（已写好）
val_mse = np.mean((X_val @ w + b - y_val) ** 2)
print("学到的权重 w:", w)
print("学到的偏置 b:", b)
print("验证集模型 MSE:", val_mse)