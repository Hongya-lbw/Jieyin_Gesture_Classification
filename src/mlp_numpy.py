"""纯 numpy 的 MLP 前向 —— TF 被 Smart App Control 拦截时的推理实现。

为什么需要它：
    本机 Smart App Control 处于强制模式，TensorFlow 的 `_pywrap_tf_session.pyd`
    被系统拦下（`DLL load failed ... 应用程序控制策略已阻止此文件`），
    因此 TFLite 路线在这台机器上不可用。训练改用 scikit-learn 的 MLP 后，
    权重导出成 .npz；这里用同一份 numpy 前向做推理，**不引入任何新二进制**。

约定（必须与 train.py 的导出一致）：
    W1/b1, W2/b2, ... 依次为全连接层；隐藏层激活 = ReLU，最后一层 = softmax。
    输入先做 (x - mean) / std（mean/std 来自训练集，存在同一个 npz 里）。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


class NumpyMLP:
    """从 .npz 加载的小型 MLP。"""

    def __init__(self, path: Path | str) -> None:
        path = Path(path)
        with np.load(path) as z:
            layers: list[tuple[np.ndarray, np.ndarray]] = []
            i = 1
            while f"W{i}" in z:
                layers.append((z[f"W{i}"].astype(np.float32), z[f"b{i}"].astype(np.float32)))
                i += 1
            if not layers:
                raise ValueError("npz 里没有 W1/b1，权重文件不完整")
            self.layers = layers
            self.mean = z["mean"].astype(np.float32) if "mean" in z else None
            self.std = z["std"].astype(np.float32) if "std" in z else None

    @property
    def in_dim(self) -> int:
        return int(self.layers[0][0].shape[0])

    @property
    def out_dim(self) -> int:
        return int(self.layers[-1][0].shape[1])

    def predict_proba(self, X) -> np.ndarray:
        x = np.asarray(X, dtype=np.float32)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if self.mean is not None and self.std is not None:
            x = (x - self.mean) / self.std
        for k, (w, b) in enumerate(self.layers):
            x = x @ w + b
            if k < len(self.layers) - 1:
                x = np.maximum(x, 0.0)
        x = x - x.max(axis=1, keepdims=True)
        e = np.exp(x)
        return (e / e.sum(axis=1, keepdims=True)).astype(np.float32)

    def predict(self, X) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)
