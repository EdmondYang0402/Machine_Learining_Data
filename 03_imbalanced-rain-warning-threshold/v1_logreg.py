"""
aus_rain_warning - V1 逻辑回归建模与阈值调优 (Rain in Australia)

严格沿用 V0 的时间切分：
- train_df: Date < '2015-01-01'
- val_df:   '2015-01-01' <= Date <= '2015-12-31'
- test_df:  Date >= '2016-01-01' (继续封存，严禁用于任何评估)

使用防泄漏的 ColumnTransformer + Pipeline 训练 LogisticRegression(max_iter=1000)，
汇报训练集与验证集表现（Bias/Variance 诊断），在验证集上扫描阈值 0.10 ~ 0.90 (步长 0.05)，
并输出 v1_threshold_curve.png。
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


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


def main() -> None:
    project_dir = Path(__file__).resolve().parent
    data_path = project_dir / "weatherAUS.csv"
    if not data_path.exists():
        print(f"[ERROR] 未找到数据文件: {data_path}")
        sys.exit(1)

    # 1. 数据读取与严格时间切分（与 V0 完全一致）
    df = pd.read_csv(data_path)
    df = df.dropna(subset=["RainTomorrow"]).copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date", ascending=True, kind="mergesort").reset_index(drop=True)
    df["y"] = (df["RainTomorrow"] == "Yes").astype(np.int64)

    # 从 Date 提取周期特征 Month_sin / Month_cos（仅依赖当前行日期，无泄漏）
    month = df["Date"].dt.month.to_numpy(dtype=np.float64)
    df["Month_sin"] = np.sin(2.0 * np.pi * month / 12.0)
    df["Month_cos"] = np.cos(2.0 * np.pi * month / 12.0)

    train_df = df[df["Date"] < "2015-01-01"].copy()
    val_df = df[(df["Date"] >= "2015-01-01") & (df["Date"] <= "2015-12-31")].copy()
    test_df = df[df["Date"] >= "2016-01-01"].copy()

    print("=" * 72)
    print("1. 严格时间切分核对 (与 V0 一致)")
    print("=" * 72)
    print(
        f"train_df (Date < 2015-01-01):              {len(train_df):>7,d} 行 "
        f"[{train_df['Date'].min().date()} ~ {train_df['Date'].max().date()}]"
    )
    print(
        f"val_df   (2015-01-01 <= Date <= 2015-12-31): {len(val_df):>5,d} 行 "
        f"[{val_df['Date'].min().date()} ~ {val_df['Date'].max().date()}]"
    )
    print(
        f"test_df  (Date >= 2016-01-01):             {len(test_df):>7,d} 行 "
        f"(继续封存，严禁评估)"
    )

    drop_cols = ["Date", "RainTomorrow", "y"]
    feature_cols = [c for c in df.columns if c not in drop_cols]

    X_train = train_df[feature_cols]
    y_train = train_df["y"].to_numpy(dtype=np.int64)
    X_val = val_df[feature_cols]
    y_val = val_df["y"].to_numpy(dtype=np.int64)

    numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in feature_cols if c not in numeric_cols]

    print(f"\n总特征数: {len(feature_cols)} (数值列 {len(numeric_cols)} 个, 类别列 {len(categorical_cols)} 个)")
    print(f"新增周期特征: Month_sin, Month_cos")

    # 2. 防泄漏预处理 Pipeline + 逻辑回归
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000)),
        ]
    )

    # 严禁数据泄漏：仅在 train_df 上 fit
    model.fit(X_train, y_train)

    y_train_prob = model.predict_proba(X_train)[:, 1]
    y_val_prob = model.predict_proba(X_val)[:, 1]

    train_m50 = compute_metrics_numpy(y_train, (y_train_prob >= 0.50).astype(np.int64))
    val_m50 = compute_metrics_numpy(y_val, (y_val_prob >= 0.50).astype(np.int64))
    train_roc_auc = roc_auc_score(y_train, y_train_prob)
    val_roc_auc = roc_auc_score(y_val, y_val_prob)
    train_pr_auc = average_precision_score(y_train, y_train_prob)
    val_pr_auc = average_precision_score(y_val, y_val_prob)

    print("\n" + "=" * 72)
    print("2. 模型表现对比 (默认阈值 0.50 | Bias / Variance 诊断)")
    print("=" * 72)
    print(f"{'Metric':<14} {'Train (train_df)':>20} {'Val (val_df)':>20} {'Gap (Train-Val)':>16}")
    print("-" * 72)
    for k in ["Accuracy", "Precision", "Recall", "F1"]:
        tr_v, va_v = train_m50[k], val_m50[k]
        print(f"{k:<14} {tr_v:>20.4f} {va_v:>20.4f} {tr_v - va_v:>+16.4f}")
    print(f"{'ROC-AUC':<14} {train_roc_auc:>20.4f} {val_roc_auc:>20.4f} {train_roc_auc - val_roc_auc:>+16.4f}")
    print(f"{'PR-AUC':<14} {train_pr_auc:>20.4f} {val_pr_auc:>20.4f} {train_pr_auc - val_pr_auc:>+16.4f}")
    print("-" * 72)
    print(
        f"Train Confusion @0.50: TP={train_m50['TP']:,d}, FP={train_m50['FP']:,d}, "
        f"FN={train_m50['FN']:,d}, TN={train_m50['TN']:,d}"
    )
    print(
        f"Val   Confusion @0.50: TP={val_m50['TP']:,d}, FP={val_m50['FP']:,d}, "
        f"FN={val_m50['FN']:,d}, TN={val_m50['TN']:,d}"
    )

    # 3. 验证集阈值扫描 (0.10 ~ 0.90, 步长 0.05)
    thresholds = np.round(np.arange(0.10, 0.901, 0.05), 2)
    records = []
    for th in thresholds:
        y_pred_th = (y_val_prob >= th).astype(np.int64)
        m = compute_metrics_numpy(y_val, y_pred_th)
        m["Threshold"] = float(th)
        records.append(m)

    scan_df = pd.DataFrame(records)

    # 关键点 1: 验证集 F1 最高的阈值
    best_f1_idx = int(scan_df["F1"].idxmax())
    best_f1_row = scan_df.loc[best_f1_idx]

    # 关键点 2: 满足 Recall >= 0.80 时的最高阈值（对应最高 Precision）
    recall_ok_df = scan_df[scan_df["Recall"] >= 0.80]
    if len(recall_ok_df) > 0:
        best_recall80_idx = int(recall_ok_df["Threshold"].idxmax())
        best_recall80_row = scan_df.loc[best_recall80_idx]
    else:
        best_recall80_row = None

    print("\n" + "=" * 72)
    print("3. 验证集 (val_df) 阈值扫描表 (0.10 ~ 0.90, 步长 0.05)")
    print("=" * 72)
    print(f"{'Threshold':>10} {'Precision':>12} {'Recall':>12} {'F1':>12}   {'Note'}")
    print("-" * 72)
    for idx, row in scan_df.iterrows():
        notes = []
        if idx == best_f1_idx:
            notes.append("<-- Max F1")
        if best_recall80_row is not None and idx == best_recall80_idx:
            notes.append("<-- Max Thr (Recall>=0.80)")
        note_str = " ".join(notes)
        print(
            f"{row['Threshold']:>10.2f} {row['Precision']:>12.4f} "
            f"{row['Recall']:>12.4f} {row['F1']:>12.4f}   {note_str}"
        )

    print("\n" + "=" * 72)
    print("4. 关键阈值点汇总 (val_df)")
    print("=" * 72)
    print(
        f"[关键点 1 - 最高 F1]\n"
        f"  Threshold = {best_f1_row['Threshold']:.2f} | "
        f"Precision = {best_f1_row['Precision']:.4f}, "
        f"Recall = {best_f1_row['Recall']:.4f}, "
        f"F1 = {best_f1_row['F1']:.4f}, "
        f"Accuracy = {best_f1_row['Accuracy']:.4f}\n"
        f"  Confusion: TP={int(best_f1_row['TP']):,d}, FP={int(best_f1_row['FP']):,d}, "
        f"FN={int(best_f1_row['FN']):,d}, TN={int(best_f1_row['TN']):,d}"
    )
    if best_recall80_row is not None:
        print(
            f"\n[关键点 2 - Recall >= 0.80 时的最高阈值 (最高 Precision)]\n"
            f"  Threshold = {best_recall80_row['Threshold']:.2f} | "
            f"Precision = {best_recall80_row['Precision']:.4f}, "
            f"Recall = {best_recall80_row['Recall']:.4f}, "
            f"F1 = {best_recall80_row['F1']:.4f}, "
            f"Accuracy = {best_recall80_row['Accuracy']:.4f}\n"
            f"  Confusion: TP={int(best_recall80_row['TP']):,d}, FP={int(best_recall80_row['FP']):,d}, "
            f"FN={int(best_recall80_row['FN']):,d}, TN={int(best_recall80_row['TN']):,d}"
        )
    else:
        print("\n[关键点 2 - Recall >= 0.80] 扫描范围内无满足 Recall >= 0.80 的阈值。")

    # 4. 绘制并保存阈值曲线 v1_threshold_curve.png
    fig_path = project_dir / "v1_threshold_curve.png"
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=150)

    ax.plot(scan_df["Threshold"], scan_df["Precision"], marker="o", linewidth=2, label="Precision")
    ax.plot(scan_df["Threshold"], scan_df["Recall"], marker="s", linewidth=2, label="Recall")
    ax.plot(scan_df["Threshold"], scan_df["F1"], marker="^", linewidth=2.5, label="F1")

    # 标注关键点 1: Max F1
    ax.axvline(best_f1_row["Threshold"], color="tab:green", linestyle="--", alpha=0.65)
    ax.scatter(
        [best_f1_row["Threshold"]],
        [best_f1_row["F1"]],
        color="tab:green",
        s=90,
        zorder=5,
        edgecolors="black",
    )
    ax.annotate(
        f"Max F1={best_f1_row['F1']:.4f}\n(thr={best_f1_row['Threshold']:.2f})",
        xy=(best_f1_row["Threshold"], best_f1_row["F1"]),
        xytext=(best_f1_row["Threshold"] + 0.05, best_f1_row["F1"] + 0.08),
        arrowprops={"arrowstyle": "->", "color": "tab:green"},
        fontsize=9,
        fontweight="bold",
        color="tab:green",
    )

    # 标注关键点 2: Recall >= 0.80 最高阈值
    if best_recall80_row is not None:
        ax.axhline(0.80, color="gray", linestyle=":", alpha=0.7, label="Recall = 0.80")
        ax.axvline(best_recall80_row["Threshold"], color="tab:orange", linestyle="--", alpha=0.65)
        ax.scatter(
            [best_recall80_row["Threshold"]],
            [best_recall80_row["Recall"]],
            color="tab:orange",
            s=90,
            zorder=5,
            edgecolors="black",
        )
        ax.annotate(
            f"Recall>=0.80\nthr={best_recall80_row['Threshold']:.2f}, "
            f"P={best_recall80_row['Precision']:.4f}, R={best_recall80_row['Recall']:.4f}",
            xy=(best_recall80_row["Threshold"], best_recall80_row["Recall"]),
            xytext=(best_recall80_row["Threshold"] + 0.06, best_recall80_row["Recall"] + 0.05),
            arrowprops={"arrowstyle": "->", "color": "tab:orange"},
            fontsize=9,
            fontweight="bold",
            color="tab:orange",
        )

    ax.set_title("V1 Logistic Regression - Validation Threshold Curve (val_df: 2015)")
    ax.set_xlabel("Classification Threshold")
    ax.set_ylabel("Score")
    ax.set_xlim(0.08, 0.92)
    ax.set_ylim(0.0, 1.05)
    ax.set_xticks(np.arange(0.10, 0.91, 0.10))
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(fig_path)
    plt.close(fig)

    print("\n" + "=" * 72)
    print(f"5. 阈值曲线已保存: {fig_path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
