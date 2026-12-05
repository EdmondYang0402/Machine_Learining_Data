"""
aus_rain_warning - V2 PyTorch MLP 建模与阈值优化 (Rain in Australia)

沿用 V0 / V1 的严格时间切分与防泄漏 ColumnTransformer 预处理：
- train_df: Date < '2015-01-01'
- val_df:   '2015-01-01' <= Date <= '2015-12-31'
- test_df:  Date >= '2016-01-01' (封存，严禁用于模型选择阶段)

模型结构：RainMLP (input_dim -> 128 -> 64 -> 1, BatchNorm1d + ReLU + Dropout 0.2)
训练配置：BCEWithLogitsLoss + Adam (lr=1e-3, weight_decay=1e-4), 20 epochs，
按验证集最低 loss 保存最佳权重 (v2_mlp_best.pt)，并输出学习曲线与阈值扫描表。
"""

import copy
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader


# ======================================================================
# 0. 随机种子与设备配置
# ======================================================================
def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ======================================================================
# 1. 数据准备与防泄漏预处理（与 V1 完全一致）
# ======================================================================
def prepare_data(data_path: Path, batch_size: int = 512):
    if not data_path.exists():
        print(f"[ERROR] 未找到数据文件: {data_path}")
        sys.exit(1)

    df = pd.read_csv(data_path)
    df = df.dropna(subset=["RainTomorrow"]).copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date", ascending=True, kind="mergesort").reset_index(drop=True)
    df["y"] = (df["RainTomorrow"] == "Yes").astype(np.int64)

    # 周期特征 Month_sin / Month_cos
    month = df["Date"].dt.month.to_numpy(dtype=np.float64)
    df["Month_sin"] = np.sin(2.0 * np.pi * month / 12.0)
    df["Month_cos"] = np.cos(2.0 * np.pi * month / 12.0)

    # 严格时间切分（test_df 继续封存严禁评估）
    train_df = df[df["Date"] < "2015-01-01"].copy()
    val_df = df[(df["Date"] >= "2015-01-01") & (df["Date"] <= "2015-12-31")].copy()
    test_df = df[df["Date"] >= "2016-01-01"].copy()

    print("=" * 72)
    print("1. 严格时间切分核对 (与 V0 / V1 一致)")
    print("=" * 72)
    print(f"train_df (Date < 2015-01-01):              {len(train_df):>7,d} 行")
    print(f"val_df   (2015-01-01 <= Date <= 2015-12-31): {len(val_df):>5,d} 行")
    print(f"test_df  (Date >= 2016-01-01):             {len(test_df):>7,d} 行 (封存)")

    drop_cols = ["Date", "RainTomorrow", "y"]
    feature_cols = [c for c in df.columns if c not in drop_cols]

    X_train_raw = train_df[feature_cols]
    X_val_raw = val_df[feature_cols]

    numeric_cols = X_train_raw.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in feature_cols if c not in numeric_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_cols,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical_cols,
            ),
        ]
    )

    # 防泄漏：只在 train_df 上 fit，val_df 仅 transform
    X_train = preprocessor.fit_transform(X_train_raw)
    X_val = preprocessor.transform(X_val_raw)

    # 确保为 float32 稠密矩阵
    if hasattr(X_train, "toarray"):
        X_train = X_train.toarray()
    if hasattr(X_val, "toarray"):
        X_val = X_val.toarray()

    X_train = np.asarray(X_train, dtype=np.float32)
    X_val = np.asarray(X_val, dtype=np.float32)
    y_train = train_df["y"].to_numpy(dtype=np.float32).reshape(-1, 1)
    y_val = val_df["y"].to_numpy(dtype=np.float32).reshape(-1, 1)

    input_dim = X_train.shape[1]
    print(f"\n预处理完成 -> X_train: {X_train.shape}, X_val: {X_val.shape}")
    print(f"input_dim = {input_dim}")

    # 封装为 PyTorch TensorDataset 和 DataLoader
    train_dataset = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    val_dataset = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val))

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, y_val.ravel().astype(np.int64), input_dim


# ======================================================================
# 2. 模型定义
# ======================================================================
class RainMLP(nn.Module):
    """3 层全连接网络 (input_dim -> 128 -> 64 -> 1)，输出 raw logits 搭配 BCEWithLogitsLoss。"""

    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),  # 输出 raw logits，不加 Sigmoid
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ======================================================================
# 3. 单个 Epoch 的训练与验证
# ======================================================================
def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """执行单个 epoch 的训练，返回按样本数加权的平均训练损失。"""
    model.train()  # 开启 Dropout 和 BatchNorm 的训练模式
    total_loss = 0.0
    total_samples = 0

    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()  # 1. 清空上一轮梯度
        logits = model(X_batch)  # 2. 前向传播
        loss = criterion(logits, y_batch)  # 3. 计算损失
        loss.backward()  # 4. 反向传播算梯度
        optimizer.step()  # 5. Adam 更新权重

        batch_size = X_batch.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / total_samples


def evaluate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, np.ndarray]:
    """在评估模式下计算平均验证损失与所有样本的预测概率。"""
    model.eval()  # 关闭 Dropout，BatchNorm 改用全局滑动均值/方差
    total_loss = 0.0
    total_samples = 0
    all_probs = []

    with torch.no_grad():  # 验证阶段不建计算图，省显存/内存且更快
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            logits = model(X_batch)
            loss = criterion(logits, y_batch)

            batch_size = X_batch.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

            probs = torch.sigmoid(logits).cpu().numpy().ravel()
            all_probs.append(probs)

    avg_loss = total_loss / total_samples
    y_prob = np.concatenate(all_probs, axis=0)
    return avg_loss, y_prob


# ======================================================================
# 4. 现成辅助函数：纯 NumPy 指标计算、阈值扫描、学习曲线绘制
# ======================================================================
def compute_metrics_numpy(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """使用纯 NumPy 手动计算混淆矩阵及二分类评估指标（安全处理分母为 0 的情况）。"""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))

    total = tp + fp + fn + tn
    accuracy = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
    }


def evaluate_and_scan(y_true: np.ndarray, y_prob: np.ndarray) -> pd.DataFrame:
    """计算默认阈值 0.50 指标、ROC-AUC/PR-AUC，并扫描 0.10 ~ 0.90 阈值寻找关键工作点。"""
    y_true = np.asarray(y_true, dtype=np.int64).ravel()
    y_prob = np.asarray(y_prob, dtype=np.float64).ravel()

    m50 = compute_metrics_numpy(y_true, (y_prob >= 0.50).astype(np.int64))
    roc_auc = roc_auc_score(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)

    print("\n" + "=" * 72)
    print("验证集 (val_df) 最佳模型表现 (默认阈值 0.50)")
    print("=" * 72)
    print(
        f"Accuracy = {m50['Accuracy']:.4f} | Precision = {m50['Precision']:.4f} | "
        f"Recall = {m50['Recall']:.4f} | F1 = {m50['F1']:.4f}"
    )
    print(f"ROC-AUC  = {roc_auc:.4f} | PR-AUC    = {pr_auc:.4f}")
    print(
        f"Confusion @0.50: TP={m50['TP']:,d}, FP={m50['FP']:,d}, "
        f"FN={m50['FN']:,d}, TN={m50['TN']:,d}"
    )

    thresholds = np.round(np.arange(0.10, 0.901, 0.05), 2)
    records = []
    for th in thresholds:
        m = compute_metrics_numpy(y_true, (y_prob >= th).astype(np.int64))
        m["Threshold"] = float(th)
        records.append(m)
    scan_df = pd.DataFrame(records)

    best_f1_idx = int(scan_df["F1"].idxmax())
    best_f1_row = scan_df.loc[best_f1_idx]

    recall_ok_df = scan_df[scan_df["Recall"] >= 0.80]
    best_recall80_idx = int(recall_ok_df["Threshold"].idxmax()) if len(recall_ok_df) > 0 else None
    best_recall80_row = scan_df.loc[best_recall80_idx] if best_recall80_idx is not None else None

    print("\n" + "=" * 72)
    print("验证集 (val_df) 阈值扫描表 (0.10 ~ 0.90, 步长 0.05)")
    print("=" * 72)
    print(f"{'Threshold':>10} {'Precision':>12} {'Recall':>12} {'F1':>12}   {'Note'}")
    print("-" * 72)
    for idx, row in scan_df.iterrows():
        notes = []
        if idx == best_f1_idx:
            notes.append("<-- Max F1")
        if best_recall80_idx is not None and idx == best_recall80_idx:
            notes.append("<-- Max Thr (Recall>=0.80)")
        print(
            f"{row['Threshold']:>10.2f} {row['Precision']:>12.4f} "
            f"{row['Recall']:>12.4f} {row['F1']:>12.4f}   {' '.join(notes)}"
        )

    print("\n" + "=" * 72)
    print("关键阈值点汇总 (val_df)")
    print("=" * 72)
    print(
        f"[关键点 1 - 最高 F1]\n"
        f"  Threshold = {best_f1_row['Threshold']:.2f} | "
        f"Precision = {best_f1_row['Precision']:.4f}, "
        f"Recall = {best_f1_row['Recall']:.4f}, "
        f"F1 = {best_f1_row['F1']:.4f}, "
        f"Accuracy = {best_f1_row['Accuracy']:.4f}"
    )
    if best_recall80_row is not None:
        print(
            f"\n[关键点 2 - Recall >= 0.80 时的最高阈值]\n"
            f"  Threshold = {best_recall80_row['Threshold']:.2f} | "
            f"Precision = {best_recall80_row['Precision']:.4f}, "
            f"Recall = {best_recall80_row['Recall']:.4f}, "
            f"F1 = {best_recall80_row['F1']:.4f}, "
            f"Accuracy = {best_recall80_row['Accuracy']:.4f}"
        )
    else:
        print("\n[关键点 2 - Recall >= 0.80] 扫描范围内无满足 Recall >= 0.80 的阈值。")

    return scan_df


def plot_learning_curve(
    train_losses: list[float],
    val_losses: list[float],
    save_path: str | Path = "v2_learning_curve.png",
) -> None:
    """绘制训练与验证 Loss 曲线并保存为图片。"""
    save_path = Path(save_path)
    if not save_path.is_absolute():
        save_path = Path(__file__).resolve().parent / save_path

    epochs = np.arange(1, len(train_losses) + 1)
    best_epoch = int(np.argmin(val_losses)) + 1
    best_val_loss = float(np.min(val_losses))

    fig, ax = plt.subplots(figsize=(8.5, 5.0), dpi=150)
    ax.plot(epochs, train_losses, marker="o", linewidth=2, label="Train Loss")
    ax.plot(epochs, val_losses, marker="s", linewidth=2, label="Val Loss")
    ax.axvline(best_epoch, color="tab:green", linestyle="--", alpha=0.65)
    ax.scatter([best_epoch], [best_val_loss], color="tab:green", s=80, zorder=5, edgecolors="black")
    ax.annotate(
        f"Best Val Loss={best_val_loss:.4f}\n(Epoch {best_epoch})",
        xy=(best_epoch, best_val_loss),
        xytext=(min(best_epoch + 1.5, len(epochs) - 2), best_val_loss + 0.02),
        arrowprops={"arrowstyle": "->", "color": "tab:green"},
        fontsize=9,
        fontweight="bold",
        color="tab:green",
    )

    ax.set_title("V2 PyTorch MLP - Learning Curve")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_xticks(epochs)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f"\n学习曲线已保存: {save_path}")


# ======================================================================
# 5. 主流程（训练循环调用骨架）
# ======================================================================
def main() -> None:
    set_seed(42)
    project_dir = Path(__file__).resolve().parent
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} (PyTorch {torch.__version__})")

    train_loader, val_loader, y_val_true, input_dim = prepare_data(
        data_path=project_dir / "weatherAUS.csv",
        batch_size=512,
    )

    model = RainMLP(input_dim).to(device)
    criterion = nn.BCEWithLogitsLoss()  # 内置 Sigmoid + BCE，数值更稳定
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    # 主训练循环（20 epochs，按最低 val_loss 保存最佳权重）
    num_epochs = 20
    train_losses: list[float] = []
    val_losses: list[float] = []
    best_val_loss = float("inf")
    best_state_dict = None
    best_val_prob = None
    best_epoch = 0

    print("\n" + "=" * 72)
    print(f"2. 开始训练 (共 {num_epochs} Epochs)")
    print("=" * 72)
    for epoch in range(1, num_epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_prob = evaluate_epoch(model, val_loader, criterion, device)

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        marker = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state_dict = copy.deepcopy(model.state_dict())
            best_val_prob = val_prob.copy()
            marker = " * (best)"

        print(
            f"Epoch [{epoch:02d}/{num_epochs:02d}] | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}{marker}"
        )

    # 加载验证集 Loss 最低的最佳权重并保存
    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)
        best_ckpt_path = project_dir / "v2_mlp_best.pt"
        torch.save(best_state_dict, best_ckpt_path)
        print(f"\n已加载并保存最佳权重 (Epoch {best_epoch}, Val Loss={best_val_loss:.4f}): {best_ckpt_path}")

    # 绘制学习曲线并执行最终验证集评估与阈值扫描
    plot_learning_curve(train_losses, val_losses, save_path=project_dir / "v2_learning_curve.png")
    evaluate_and_scan(y_val_true, best_val_prob)


if __name__ == "__main__":
    main()
