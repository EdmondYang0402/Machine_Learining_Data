from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


SEED = 42
BATCH_SIZE = 128
EPOCHS = 15
LEARNING_RATE = 1e-3

TRAIN_PATH = Path("data/mnist/train.npz")
VAL_PATH = Path("data/mnist/validation.npz")
CHECKPOINT_PATH = Path("checkpoints/mnist_mlp_v1.pt")


def set_seed(seed: int = SEED) -> None:
    """固定随机种子，保证每次训练可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_mnist_npz(path: Path) -> TensorDataset:
    """读取 MNIST npz（禁用 pickle），并将 uint8 像素归一化到 [0, 1]。"""
    with np.load(path, allow_pickle=False) as data:
        images = data["images"]
        labels = data["labels"]

    assert images.ndim == 3 and images.shape[1:] == (28, 28), f"Unexpected shape: {images.shape}"
    assert images.dtype == np.uint8 and labels.dtype == np.uint8, "Expected uint8 arrays"
    assert images.shape[0] == labels.shape[0], "Sample count mismatch"

    x = torch.from_numpy(images).to(torch.float32) / 255.0
    y = torch.from_numpy(labels).to(torch.long)
    return TensorDataset(x, y)


class DigitMLP(nn.Module):
    """第一版全连接神经网络：28×28 -> 784 -> 256 -> 128 -> 10 类。"""

    def __init__(self) -> None:
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(28 * 28, 256)
        self.act1 = nn.ReLU()
        self.fc2 = nn.Linear(256, 128)
        self.act2 = nn.ReLU()
        self.fc3 = nn.Linear(128, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """返回未归一化的十类得分 logits，形状 (B, 10)。"""
        x = self.flatten(x)
        x = self.act1(self.fc1(x))
        x = self.act2(self.fc2(x))
        logits = self.fc3(x)
        return logits

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """通过 Softmax 输出十类概率分布，每行概率之和为 1。"""
        return torch.softmax(self.forward(x), dim=-1)


@torch.no_grad()
def verify_mini_batch(model: DigitMLP, dataset: TensorDataset, device: torch.device) -> None:
    """在训练前用 4 张图片的小批次核对形状、前向计算、Softmax 与交叉熵损失。"""
    model.eval()
    x_batch, y_batch = dataset[:4]
    x_batch, y_batch = x_batch.to(device), y_batch.to(device)

    flat = model.flatten(x_batch)
    h1 = model.act1(model.fc1(flat))
    h2 = model.act2(model.fc2(h1))
    logits = model.fc3(h2)
    probs = torch.softmax(logits, dim=-1)

    # 手工用 Softmax 概率计算负对数似然，与 PyTorch CrossEntropyLoss 核对一致性
    manual_loss = -torch.log(probs[torch.arange(len(y_batch), device=device), y_batch]).mean()
    ce_loss = nn.CrossEntropyLoss()(logits, y_batch)

    print("=== 小批次（4 张图）前向与损失自检 ===")
    print(f"输入图像 x      : {tuple(x_batch.shape)}, 取值范围 [{x_batch.min():.2f}, {x_batch.max():.2f}]")
    print(f"展平向量 flat   : {tuple(flat.shape)}")
    print(f"隐藏层 1 (ReLU) : {tuple(h1.shape)}")
    print(f"隐藏层 2 (ReLU) : {tuple(h2.shape)}")
    print(f"输出层 logits   : {tuple(logits.shape)}")
    print(f"Softmax 概率    : {tuple(probs.shape)}, 每张图概率和 {probs.sum(dim=-1).cpu().numpy().round(4)}")
    print(
        f"损失核对        : 手算 -log(Softmax) = {manual_loss.item():.6f} | "
        f"CrossEntropyLoss = {ce_loss.item():.6f}\n"
    )


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        batch_size = y.size(0)
        total_loss += loss.item() * batch_size
        correct += (logits.argmax(dim=-1) == y).sum().item()
        total += batch_size

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, list[float]]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    class_correct = [0] * 10
    class_total = [0] * 10

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)

        preds = logits.argmax(dim=-1)
        batch_size = y.size(0)
        total_loss += loss.item() * batch_size
        correct += (preds == y).sum().item()
        total += batch_size

        for label, pred in zip(y.tolist(), preds.tolist()):
            class_total[label] += 1
            if label == pred:
                class_correct[label] += 1

    per_class_acc = [
        (class_correct[c] / class_total[c] if class_total[c] > 0 else 0.0)
        for c in range(10)
    ]
    return total_loss / total, correct / total, per_class_acc


def main() -> None:
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"运行设备: {device}")

    train_dataset = load_mnist_npz(TRAIN_PATH)
    val_dataset = load_mnist_npz(VAL_PATH)
    print(f"MNIST 数据集: 训练集 {len(train_dataset)} 张 | 验证集 {len(val_dataset)} 张（第一阶段不使用测试集）\n")

    generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, generator=generator)
    val_loader = DataLoader(val_dataset, batch_size=256, shuffle=False)

    model = DigitMLP().to(device)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"模型结构: DigitMLP (784 -> 256 -> 128 -> 10), 参数量: {param_count:,}\n")

    verify_mini_batch(model, train_dataset, device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_val_acc = 0.0
    best_val_loss = float("inf")
    best_epoch = 0
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)

    print("=== 开始训练 ===")
    start_time = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, _ = evaluate(model, val_loader, criterion, device)

        is_best = val_acc > best_val_acc or (val_acc == best_val_acc and val_loss < best_val_loss)
        if is_best:
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_acc": val_acc,
                    "val_loss": val_loss,
                    "seed": SEED,
                },
                CHECKPOINT_PATH,
            )

        marker = " *" if is_best else ""
        print(
            f"Epoch {epoch:02d}/{EPOCHS:02d} | "
            f"Train Loss: {train_loss:.4f}, Acc: {train_acc * 100:.2f}% | "
            f"Val Loss: {val_loss:.4f}, Acc: {val_acc * 100:.2f}%{marker}"
        )

    elapsed = time.perf_counter() - start_time
    print(f"\n训练完成，耗时 {elapsed:.1f}s。最佳验证集表现在第 {best_epoch} 轮。")

    # 加载验证集最佳权重并输出各类别准确率
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    val_loss, val_acc, per_class_acc = evaluate(model, val_loader, criterion, device)

    print(f"=== 验证集最终评估（Epoch {best_epoch} 最佳权重）===")
    print(f"Validation Loss: {val_loss:.4f} | Validation Accuracy: {val_acc * 100:.2f}% ({int(round(val_acc * len(val_dataset)))}/{len(val_dataset)})")
    per_digit_str = " | ".join(f"{d}: {acc * 100:.1f}%" for d, acc in enumerate(per_class_acc))
    print(f"各类别准确率: {per_digit_str}")


if __name__ == "__main__":
    main()
