"""
aus_rain_warning - V0 基线实验 (Rain in Australia)

严格按时间切分数据集：
- train_df: Date < '2015-01-01'
- val_df:   '2015-01-01' <= Date <= '2015-12-31'
- test_df:  Date >= '2016-01-01' (仅统计行数，严禁用于评估)

在 val_df 上使用纯 NumPy 手动计算两个基线指标：
- V0 持续性基线 (Persistence): RainToday == 'Yes' (缺失填 'No') -> 1, else 0
- V0-Dummy 偷懒基线 (Dummy):   永远预测 0
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd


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
    data_path = Path(__file__).resolve().parent / "weatherAUS.csv"
    if not data_path.exists():
        print(
            f"[ERROR] 未找到数据文件: {data_path}\n"
            f"请将 Kaggle 'Rain in Australia' 的 weatherAUS.csv 放置到该路径后重新运行。"
        )
        sys.exit(1)

    # 1. 读取数据并打印形状与缺失值比例最高的前 10 列
    df = pd.read_csv(data_path)
    print("=" * 68)
    print("1. 原始数据概览")
    print("=" * 68)
    print(f"数据文件: {data_path}")
    print(f"原始数据形状: {df.shape[0]} 行 x {df.shape[1]} 列")

    missing_ratio = df.isna().mean().sort_values(ascending=False)
    missing_count = df.isna().sum().loc[missing_ratio.index]
    top10_missing = pd.DataFrame(
        {
            "MissingCount": missing_count.head(10),
            "MissingRatio": missing_ratio.head(10),
        }
    )
    print("\n缺失值比例最高的前 10 列:")
    print(f"{'Column':<20} {'MissingCount':>14} {'MissingRatio':>14}")
    print("-" * 50)
    for col, row in top10_missing.iterrows():
        print(f"{col:<20} {int(row['MissingCount']):>14,d} {row['MissingRatio']:>13.2%}")

    # 2. 清洗标签、解析时间并按时间升序排列
    raw_rows = len(df)
    df = df.dropna(subset=["RainTomorrow"]).copy()
    dropped_rows = raw_rows - len(df)

    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date", ascending=True, kind="mergesort").reset_index(drop=True)
    df["y"] = (df["RainTomorrow"] == "Yes").astype(np.int64)

    print("\n" + "=" * 68)
    print("2. 标签清洗与严格按时间切分（严禁随机打乱）")
    print("=" * 68)
    print(f"删除 RainTomorrow 为空的行数: {dropped_rows:,d} (剩余 {len(df):,d} 行)")

    # 严格按时间切分
    train_df = df[df["Date"] < "2015-01-01"].copy()
    val_df = df[(df["Date"] >= "2015-01-01") & (df["Date"] <= "2015-12-31")].copy()
    test_df = df[df["Date"] >= "2016-01-01"].copy()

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
        f"(封存，严禁用于任何评估)"
    )

    val_pos_rate = float(np.mean(val_df["y"].to_numpy()))
    print(f"\n验证集正样本比例 (RainTomorrow == 'Yes'): {val_pos_rate:.2%} "
          f"({int(np.sum(val_df['y'].to_numpy())):,d} / {len(val_df):,d})")

    # 3. 在验证集 val_df 上构建两个基线预测
    y_val = val_df["y"].to_numpy(dtype=np.int64)

    # V0 持续性基线: 今天下雨 (RainToday == 'Yes', 缺失填 'No') -> 1, 否则 0
    rain_today_filled = val_df["RainToday"].fillna("No")
    y_pred_persistence = (rain_today_filled == "Yes").to_numpy(dtype=np.int64)

    # V0-Dummy 偷懒基线: 永远预测 0
    y_pred_dummy = np.zeros(len(val_df), dtype=np.int64)

    # 4. 使用纯 NumPy 手动计算指标并对比打印
    metrics_persistence = compute_metrics_numpy(y_val, y_pred_persistence)
    metrics_dummy = compute_metrics_numpy(y_val, y_pred_dummy)

    print("\n" + "=" * 68)
    print("3. 验证集 (val_df) 基线评估对比 (纯 NumPy 手动计算)")
    print("=" * 68)
    headers = ["Metric", "V0 持续性基线 (Persistence)", "V0-Dummy 偷懒基线 (All 0)"]
    print(f"{headers[0]:<14} {headers[1]:>28} {headers[2]:>26}")
    print("-" * 70)

    for key in ["TP", "FP", "FN", "TN"]:
        print(f"{key:<14} {metrics_persistence[key]:>28,d} {metrics_dummy[key]:>26,d}")
    print("-" * 70)
    for key in ["Accuracy", "Precision", "Recall", "F1"]:
        print(f"{key:<14} {metrics_persistence[key]:>28.4f} {metrics_dummy[key]:>26.4f}")
    print("=" * 68)


if __name__ == "__main__":
    main()
