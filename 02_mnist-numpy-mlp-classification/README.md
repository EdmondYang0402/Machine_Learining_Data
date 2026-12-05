# 02. Implementing a Multilayer Perceptron from Scratch in NumPy for MNIST Digit Classification

NumPyによる多層パーセプトロン（MLP）スクラッチ実装とMNIST手書き数字分類

## Overview
Implements a 2-layer Multilayer Perceptron (MLP) **from scratch in pure NumPy** (`Practice.py`)—including He initialization, ReLU activation, numerically stable Softmax, analytical backpropagation, and mini-batch SGD—and benchmarks it against a 3-layer PyTorch MLP (`main.py`) on MNIST.

## Dataset & Split
- **Dataset**: MNIST handwritten digits (28×28 grayscale images, 10 classes, normalized to `[0.0, 1.0]` `float32`).
- **Splits** (`seed = 42`):
  - Train: **55,000** images (`data/mnist/train.npz`)
  - Validation: **5,000** images (`data/mnist/validation.npz`)
  - Test: **Sealed** (reserved for final evaluation after hyperparameter & domain-shift experiments)

## Verified Results (Validation Set)

| Implementation | Architecture & Optimizer | Best Epoch | Val Loss | Val Accuracy |
| :--- | :--- | :---: | :---: | :---: |
| **Pure NumPy MLP (`Practice.py`)** | `784 -> 256 (ReLU) -> 10 (Softmax)`, Mini-batch SGD (`lr=0.2`, `bs=128`) | Epoch 19 / 20 | **0.0770** | **97.88%** |
| **PyTorch MLP (`main.py`)** | `784 -> 256 -> 128 -> 10` (235,146 params), Adam (`lr=1e-3`, `bs=128`) | Epoch 11 / 15 | 0.1047 | 97.60% |

## How to Run
Place `train.npz` and `validation.npz` under `data/mnist/`, then run:
```bash
python Practice.py   # Pure NumPy MLP from scratch
python main.py       # PyTorch 3-layer MLP comparison
```
