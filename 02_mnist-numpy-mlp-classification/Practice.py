import numpy as np


def load_mnist(path: str):
    # 1. 按约定读取 npz（禁止 pickle）
    with np.load(path, allow_pickle=False) as data:
        images = data["images"]  # (N, 28, 28), uint8, 0~255
        labels = data["labels"]  # (N,), uint8, 0~9

    # 2. 展平为 (N, 784) 并归一化到 [0.0, 1.0] 的 float32
    x = images.reshape(len(images), -1).astype(np.float32) / 255.0
    y = labels.astype(np.int64)
    return x, y

def init_params(input_dim=784, hidden_dim=256, num_classes=10, seed=42):
    rng = np.random.default_rng(seed)
    params = {
        "W1": (rng.standard_normal((input_dim, hidden_dim)) * np.sqrt(2.0 / input_dim)).astype(np.float32),
        "b1": np.zeros((1, hidden_dim), dtype=np.float32),
        "W2": (rng.standard_normal((hidden_dim, num_classes)) * np.sqrt(1.0 / hidden_dim)).astype(np.float32),
        "b2": np.zeros((1, num_classes), dtype=np.float32),
    }
    return params


def softmax(logits: np.ndarray) -> np.ndarray:
    # 每行减最大值，数学结果不变，但可以防止 exp 溢出
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_z = np.exp(shifted)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


def forward(x: np.ndarray, params: dict):
    z1 = x @ params["W1"] + params["b1"]      # (B, 256)
    a1 = np.maximum(0.0, z1)                  # ReLU: (B, 256)
    logits = a1 @ params["W2"] + params["b2"] # (B, 10)
    probs = softmax(logits)                   # (B, 10)
    # 保存前向传播中间结果，供反向传播计算梯度使用
    cache = (x, z1, a1, probs)
    return probs, cache

def backward(cache, y: np.ndarray, params: dict) -> dict:
    x, z1, a1, probs = cache
    batch_size = len(y)

    # 1. 输出层梯度：probs 减去真实标签的 one-hot，再除以 batch_size
    dlogits = probs.copy()
    dlogits[np.arange(batch_size), y] -= 1.0
    dlogits /= batch_size

    # 2. 第二层 (a1 -> logits) 的参数梯度
    dW2 = a1.T @ dlogits
    db2 = np.sum(dlogits, axis=0, keepdims=True)

    # 3. 误差传回隐藏层，再过 ReLU 的导数（z1 > 0 放行，否则挡住变 0）
    da1 = dlogits @ params["W2"].T
    dz1 = da1 * (z1 > 0)

    # 4. 第一层 (x -> z1) 的参数梯度
    dW1 = x.T @ dz1
    db1 = np.sum(dz1, axis=0, keepdims=True)

    return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}


def cross_entropy_loss(probs: np.ndarray, y: np.ndarray) -> float:
    batch_size = len(y)
    # 挑出每张图对应“真实标签”的预测概率，形状 (B,)
    correct_probs = probs[np.arange(batch_size), y]
    # 加上 1e-12 防止极端情况下算 log(0) 报错
    return float(-np.mean(np.log(correct_probs + 1e-12)))

def evaluate(x: np.ndarray, y: np.ndarray, params: dict):
    probs, _ = forward(x, params)
    loss = cross_entropy_loss(probs, y)
    acc = float(np.mean(np.argmax(probs, axis=1) == y))
    return loss, acc


if __name__ == "__main__":
    x_train, y_train = load_mnist("data/mnist/train.npz")
    x_val, y_val = load_mnist("data/mnist/validation.npz")


    print("训练集:", x_train.shape, x_train.dtype, f"范围 [{x_train.min():.1f}, {x_train.max():.1f}]")
    print("验证集:", x_val.shape, x_val.dtype, f"范围 [{x_val.min():.1f}, {x_val.max():.1f}]")
    print("前 10 个训练标签:", y_train[:10])

    params = init_params()
    x_batch, y_batch = x_train[:4], y_train[:4]
    probs, (_, z1, a1, _) = forward(x_batch, params)

    print("z1 形状:", z1.shape, "| a1 形状:", a1.shape, "| probs 形状:", probs.shape)
    print("每张图概率和:", probs.sum(axis=1).round(4))
    print("第 1 张图预测概率:", probs[0].round(3))

    loss = cross_entropy_loss(probs, y_batch)
    preds = np.argmax(probs, axis=1)
    print("真实标签:", y_batch, "| 模型预测:", preds, f"| 初始 Loss: {loss:.4f}")

    print("\n=== Starting NumPy MLP Training (From Scratch) ===")
    params = init_params(seed=42)
    rng = np.random.default_rng(42)
    epochs = 20
    batch_size = 128
    lr = 0.2
    best_val_acc = 0.0

    for epoch in range(1, epochs + 1):
        # 1. 每轮开始前打乱训练集顺序
        perm = rng.permutation(len(x_train))
        x_shuf, y_shuf = x_train[perm], y_train[perm]

        # 2. 按 128 张一批，分批前向 -> 反向 -> 梯度下降
        for start in range(0, len(x_train), batch_size):
            xb = x_shuf[start: start + batch_size]
            yb = y_shuf[start: start + batch_size]

            probs, cache = forward(xb, params)
            grads = backward(cache, yb, params)
            for key in params:
                params[key] -= lr * grads[key]

        # 3. 每轮结束后分别看训练集和验证集成绩
        train_loss, train_acc = evaluate(x_train, y_train, params)
        val_loss, val_acc = evaluate(x_val, y_val, params)
        mark = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            mark = " *"

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"Train Loss: {train_loss:.4f}, Acc: {train_acc * 100:.2f}% | "
            f"Val Loss: {val_loss:.4f}, Acc: {val_acc * 100:.2f}%{mark}"
        )

    print(f"\nBest Validation Accuracy (NumPy MLP): {best_val_acc * 100:.2f}%")