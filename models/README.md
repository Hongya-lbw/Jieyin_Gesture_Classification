# models 目录说明

默认模型（CPU，63 维）：

| 文件 | 用途 |
|---|---|
| `seal_mlp.npz` | 权重 + 训练集 mean/std；`infer.py` / `server.py` 默认使用 |
| `labels.json` | 13 类顺序（唯一真源） |
| `norm_stats.json` | 标准化参数（与训练一致；numpy 推理也会从 npz 读取同一份） |
| `metrics.json` | 测试指标、逐类召回、混淆矩阵、切分说明、坏例、局限 |
| `history.json` | 训练曲线 |
| `splits.json` | 切分清单 |
| `confusion.png` | 混淆矩阵图 |

- 输入：63 维（单手 21 点 × x,y,z，腕点平移 + 尺度归一化）
- 结构：128 → 64 → 13，17,293 参数
- 同条件测试：99.15% / macro-F1 0.9914
- 推理：纯 NumPy；不需要 TensorFlow

## 使用

```powershell
python src\server.py                          # 网页默认加载 seal_mlp.npz
python src\infer.py                           # 桌面实时识别
python src\infer.py --model seal_mlp.npz      # 显式指定
```

## 可选实验

可选的 128 维 PyTorch 实验（`seal_mlp_torch.npz` 等）**不在本仓库的默认发布中**，以免与“普通 Windows CPU 可运行”的主路径混淆。若你自行训练了 128 维模型，可：

```powershell
python src\server.py --model <你的模型名>.npz
```

## 注意

- 重新训练会覆盖 `seal_mlp.npz`；演示前先备份 `models/`。
- 换模型后要重启服务。
- 详细指标与局限见 [`../MODEL_CARD.md`](../MODEL_CARD.md) 和 `metrics.json`。
