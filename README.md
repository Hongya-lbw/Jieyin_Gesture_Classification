# 结印 · 手势识别 / Seal Gesture Recognition

> 用 21 个手部关键点和一个小型 MLP，在普通 Windows CPU 上完成“结印”手势识别的采集—训练—推理闭环。

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Platform](https://img.shields.io/badge/Platform-Windows%2010%2F11-lightgrey)
![License](https://img.shields.io/badge/Code-MIT-green)

这是一个面向青少年科创/教学的完整小项目：摄像头画面经过 MediaPipe 提取手部 21 个关键点，归一化为 63 维特征，由约 1.7 万参数的轻量 MLP 判断属于哪一类结印；配套一个采集与识别一体的网页工作台。默认路径在 **Windows + CPU** 上即可完成训练与推理，不需要独立显卡，也不需要 TensorFlow。

**作者**：Hongya_lbw、Jiahua Liu  
**仓库**：[Hongya-lbw/Jieyin_Gesture_Classification](https://github.com/Hongya-lbw/Jieyin_Gesture_Classification)

> 说明：本项目的“结印”灵感来自《火影忍者》中的结印文化，但仓库不包含官方角色/标志/截图，也与权利方无关联；详见 `THIRD_PARTY_NOTICES.md`。

---

## 功能

- **13 类结印**：子、丑、寅、卯、辰、巳、午、未、申、酉、戌、亥 + 无/自然手型。
- **完整闭环**：网页采集台 → 数据质检 → 模型训练 → 导出 → 网页实时推理。
- **可解释特征**：21 点 → 63 维 → 13 类概率，每一步都能画出来。
- **采集门控**：单手优先右手；双手按腕点匹配；连续稳定帧、手部大小/出画/置信度阈值；去重与手数平滑。
- **实时交互**：置信度、Top-3、5 帧多数投票、目标挑战。
- **小模型**：63 维 MLP（128→64→13），约 1.7 万参数，模型文件约 65 KB；推理只用 NumPy。

```text
摄像头 → MediaPipe 21 点 → 腕点平移/尺度归一 → 63 维特征 → 轻量 MLP → 类别 + 置信度
                    │                                         │
                    └── 采集台：门控/去重/CSV                    └── 网页工作台：Top-3 / 目标挑战
```

---

## 快速开始（Windows）

### 1. 安装

需要 **Python 3.12（64 位）**。推荐使用独立环境：

```powershell
cd D:\path\to\this\repo
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install -r requirements.txt
```

> 只用默认模型做识别，`requirements.txt` 就够了；只有重新训练才需要 `requirements-train.txt`。

### 2. 启动

双击 **`采集数据.bat`**，或者：

```powershell
python src\server.py
```

浏览器打开：

```text
http://127.0.0.1:8765/
```

- `/`：新版工作台（顶栏切换「采集数据 / 推理测试」）
- `/collector.html`：旧版采集台
- `/recognize`：旧版识别页

> 摄像头同一时间只能给一个程序用；如果同时开 `src/infer.py`，网页会拿不到画面。
> 画面全灰时，先检查笔记本的物理隐私挡板/按钮，再看 Windows「设置 → 隐私 → 相机」。

### 3. 第一次识别

打开「推理测试」，把手放进画面，保持约半秒；页面显示类别、置信度和 Top-3。也可以在右侧选一个目标手印，玩“目标挑战”。

---

## 项目结构

```text
├─ src/                 Python：采集服务、训练、推理、数据质检
├─ web/                 前端：新版工作台 + 旧版采集/识别页
├─ models/              默认 63 维模型与训练报告
├─ data/raw/            示例数据（14 个会话、1564 帧、手部关键点）
├─ mockup/              早期设计原型（静态 HTML）
├─ 采集数据.bat          双击启动（自动选择可用 Python）
├─ requirements.txt     运行依赖（OpenCV / MediaPipe / NumPy / Pillow）
├─ requirements-train.txt 训练依赖（scikit-learn / pandas）
├─ RUN.md               完整运行与排错
├─ DESIGN.md            系统设计文档
├─ README_开始使用.md    给孩子/家长的简明说明
├─ MODEL_CARD.md        模型卡：数据、指标、局限
└─ DATASET_CARD.md      数据卡：类别、采集规则、许可
```

---

## 数据与模型

### 数据

- 13 类，14 个会话，共 **1564 帧**；每帧是 21 个手部关键点的 `x,y,z` 坐标，不含照片。
- 当前条件：`desk_day` / `mid`（单一光照、单一距离档）。
- 采集规则：单手优先右手；双手按腕点匹配；连续稳定帧、手部大小/置信度阈值；去重与手数平滑。
- 数据格式与采集方法见 `DATASET_CARD.md`；发布数据只保留有帧会话（本地的空会话归档在 `data/_archive/`，不入库）。

> 数据只包含关键点，不包含人脸或照片。若学校/家长不允许公开数据，请在发布前删除 `data/raw/`，模型与代码仍可独立使用。

### 模型

| 项 | 值 |
|---|---|
| 输入 | 63 维（21 点 × x,y,z，腕点平移 + 尺度归一） |
| 结构 | MLP：128 → 64 → 13 |
| 参数量 | 17,293 |
| 文件 | `models/seal_mlp.npz`（约 65 KB） |
| 训练 | scikit-learn，CPU |
| 推理 | 纯 NumPy 前向，无需 TensorFlow |
| 同条件测试 | 99.15% / macro-F1 0.9914（基线逻辑回归 97.45%） |
| 局限 | 单一光照、多数类别仅 1 个会话、逐类分层切分；跨背景/跨人未验证 |

详见 `MODEL_CARD.md` 与 `models/metrics.json`。

![confusion matrix](models/confusion.png)

> 仓库默认只包含 63 维 CPU 模型。可选的 128 维 PyTorch 实验不包含在本仓库中；默认发布只保留可在普通 Windows CPU 上运行的路径。

---

## 重新训练

```powershell
python src\dataset.py check        # 数据质检
python src\train.py                # 训练 + 评估 + 导出到 models/
```

- `train.py` 会按会话切分；每类 ≥3 个会话才是真正的分组切分，否则退化为逐类分层，并在 `models/metrics.json` 里写明。
- **训练会覆盖 `models/seal_mlp.npz`**；正式演示前先备份 `models/`。
- 换数据目录：`python src\train.py --data data\raw`。
- 只做冒烟测试：`python src\train.py --out models\experiment`（不要覆盖正式模型）。
- 重新训练后要**重启服务**，模型只在启动时加载一次。

---

## 文档

- [RUN.md](RUN.md)：安装、采集、训练、排错、已知限制
- [DESIGN.md](DESIGN.md)：架构、特征、数据契约、评测设计
- [README_开始使用.md](README_开始使用.md)：给孩子/家长的简明说明
- [MODEL_CARD.md](MODEL_CARD.md) / [DATASET_CARD.md](DATASET_CARD.md)：模型卡 / 数据卡
- [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)：第三方组件与《火影忍者》素材说明

---

## 已知限制

- 当前数据只有一种光照/背景，每类会话有限；99.1% 是**同条件**结果，换环境会下降。
- MediaPipe 在两手重叠超过约 35% 时可能只返回一只手；重叠手势需要补数据/改模型。
- 采集门控仍偏“硬阈值”，手抖时可能丢弃较多帧；后续计划改为自适应阈值 + 软门控 + 质量标注。
- 本项目是教学/科创演示，**不用于医疗诊断、安防或身份识别**。

---

## 贡献

欢迎提 Issue / PR。请先阅读 [CONTRIBUTING.md](CONTRIBUTING.md)。

- 不要提交人脸照片、个人身份信息或未经同意的数据；
- 不要提交《火影忍者》官方图片/标志；文化引用请注明；
- 使用 AI 辅助生成的代码/文档请在 PR 中说明。

---

## 许可与引用

- 代码 / 模型：**MIT**（见 [LICENSE](LICENSE)）
- 数据 / 文档：**CC BY 4.0**（见 [LICENSES.md](LICENSES.md)）
- 第三方组件：见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
- 引用信息：见 [CITATION.cff](CITATION.cff)（仓库：<https://github.com/Hongya-lbw/Jieyin_Gesture_Classification>）

如果使用本项目，建议引用：

> Hongya_lbw、Jiahua Liu. *结印 · 手势识别：基于 21 个关键点与轻量 MLP 的低成本手势交互系统*. 2026.

---

## 致谢

- [MediaPipe](https://mediapipe.dev/)：手部 21 点检测（预训练）
- [OpenCV](https://opencv.org/)：摄像头、图像处理与绘制
- [scikit-learn](https://scikit-learn.org/)：轻量 MLP 训练
- [NumPy](https://numpy.org/)：特征与推理
- [Pillow](https://python-pillow.org/)：中文文字绘制
- 结印文化灵感来自《火影忍者》（岸本齐史）；本项目不含官方素材，与权利方无关联
- 开发过程中使用 AI Agent 辅助代码、排错与文档；设计取舍、数据采集与验证由学生和指导老师完成

---

## English summary

A low-cost, CPU-only hand-seal recognition project for STEM education. It uses OpenCV for camera I/O, MediaPipe for 21 hand landmarks, a 63-dimensional normalized feature vector, and a small MLP (17K parameters) trained with scikit-learn. The repository includes a web workbench for data collection and real-time inference, a 13-class dataset (14 sessions, 1564 frames, landmarks only), and honest evaluation notes. The default model reaches 99.15% on a same-condition test set; cross-background and cross-person generalization still require more data. Code is MIT-licensed; data and written documentation are CC BY 4.0.
