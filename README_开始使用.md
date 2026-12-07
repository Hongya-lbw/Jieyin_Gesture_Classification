# 结印手势识别 · 开始使用

这是一个“摄像头认手印”的小项目：用 MediaPipe 找出手的 21 个关键点，把手的形状变成 63 个数字，再用一个小神经网络判断是哪个印。

> 这份说明写给拿到压缩包的人和家长。第一次使用按“安装 → 启动 → 检查摄像头”三步走即可。

---

## 1. 电脑要求

- Windows 10 / 11，64 位；
- 摄像头（笔记本自带即可）；
- Python **3.12**（64 位）；
- 不需要 NVIDIA 显卡，也**不需要 TensorFlow**。

模型已经训练好，推理用纯 numpy 就能跑。

---

## 2. 第一次安装（只需一次）

1. 安装 Python 3.12：<https://www.python.org/downloads/windows/>  
   安装时勾选 **Add python.exe to PATH**。
2. 把压缩包解压到一个**没有中文和空格**的路径，例如 `D:\seal_project`。
3. 打开 PowerShell，进入解压后的文件夹：

```powershell
cd D:\seal_project
```

4. 建一个独立环境（推荐，坏了可以直接删掉重来）：

```powershell
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install -r requirements.txt
```

> 如果学校电脑已经装好 conda 环境，也可以先 `conda activate 环境名`，再双击启动脚本。
>
> `采集数据.bat` 会按顺序尝试：项目里的 `.venv` → 环境变量 `SEAL_PYTHON` →
> `%USERPROFILE%\.conda\envs\seal` → PATH 里的 `python` → `py -3.12`，
> 并且会**实际导入一次 `mediapipe.python.solutions.hands`**，只有通过才使用。
> 这样可以避免误选到 Python 3.13 / 新版 mediapipe（没有旧 `solutions` 接口）而报错。

5. 只有想重新训练模型时，才需要再装：

```powershell
python -m pip install -r requirements-train.txt
```

---

## 3. 启动

双击 **`采集数据.bat`**，或者在 PowerShell 里：

```powershell
python src\server.py
```

浏览器会自动打开：

```text
http://127.0.0.1:8765/
```

顶栏有两个模式：

| 模式 | 用途 |
|---|---|
| **采集数据** | 选类别、采帧、看门控、跑采集计划、质检 |
| **推理测试** | 实时显示手印、置信度、Top-3；目标挑战 |

> 浏览器没自动打开时，手动访问上面的地址即可。
> 服务不是开机自启：关掉黑色命令行窗口 = 服务停止。

---

## 4. 摄像头打不开 / 画面全灰

先按这个顺序检查：

1. 笔记本的**物理隐私挡板/按钮**是不是把摄像头关了（这是最常见的原因）；
2. Windows「设置 → 隐私和安全性 → 相机」是否允许桌面应用访问；
3. 关闭可能占用摄像头的程序：腾讯会议、微信、浏览器里的会议页面等；
4. 点页面上的「**换个摄像头**」；
5. 用 Windows 自带的「相机」App 验证硬件是否正常。

页面的橙色提示条会显示当前摄像头序号/后端，并附同样的排查步骤。

---

## 5. 采集、训练、识别

### 采集

1. 在「采集数据」里点一个类别（如「子」）；
2. 摆好手印，保持不动；
3. 看右下角门控灯：检测到手、连续稳定、质量达标都变绿才会写入；
4. 到达目标帧数自动结束，或点「结束本轮」。

数据保存在 `data/raw/session_*/samples.csv`。

### 质检

```powershell
python src\dataset.py check
```

### 重新训练（可选）

```powershell
python src\train.py
```

会读取 `data/raw`，训练 63 维 / 128 维两套模型，按验证集选一套，导出到 `models/`。

> 训练会覆盖 `models/seal_mlp.npz`，重要演示前先把 `models` 文件夹复制一份备份。
> 训练完要**重启服务**，模型只在启动时加载。

### 识别

- 网页：打开顶栏「推理测试」；
- 桌面窗口：`python src\infer.py`（需要摄像头空闲，不能和网页服务同时开）；
- 换模型：`python src\server.py --model seal_mlp_torch.npz`（128 维版本）。

---

## 6. 模型与精度（请如实说明）

- 模型：63 维 MLP（128→64→13），参数量约 1.7 万；
- 测试集：准确率 **99.1%**，macro-F1 **0.991**（基线逻辑回归 97.4%）；
- 但数据只有一种光照、每类 1 个会话，切分是逐类分层，**这个数字偏乐观**；
- 换人、换背景、换光线时准确率会下降，属于正常现象。

详细报告在 `models/metrics.json`，混淆矩阵在 `models/confusion.png`。

---

## 7. 文件夹里有什么

```text
├─ src/                   Python 程序（采集服务、训练、推理）
├─ web/                   前端页面（新版工作台 + 旧版页面）
├─ models/                训练好的模型与报告
├─ data/raw/              示例采集数据（14 个有帧的会话）
├─ mockup/                早期设计原型（只用于查看）
├─ 采集数据.bat          双击启动
├─ requirements.txt       运行依赖
├─ requirements-train.txt 训练依赖（可选）
├─ RUN.md                 完整运行与排错说明
└─ DESIGN.md              系统设计文档
```

> 压缩包里**没有**：采集日志、测试/归档数据、教师的 Word 报告。
> 示例数据是手部关键点（坐标数字），不是照片。

---

## 8. 常见问题

| 现象 | 处理 |
|---|---|
| 双击 bat 提示找不到 Python | 安装 Python 3.12 并勾选 Add to PATH，或先激活环境 |
| 启动后报 `mediapipe 没有 solutions.hands` | 启动脚本选到了 Python 3.13 / 新版 mediapipe；按第 2 节用 Python 3.12 + `requirements.txt`，或设置 `SEAL_PYTHON` 指向正确环境的 `python.exe` |
| 端口 8765 被占用 | 程序会自动换到 8766…，看黑色窗口打印的地址 |
| 网页显示“服务已停止” | 黑窗口被关了；重新双击 bat，`Ctrl+F5` 刷新 |
| 推理不显示结果 | 手要完整入镜，光线足够；先看摄像头画面是否正常 |
| 训练很快但精度低 | 先跑 `dataset.py check`，检查类别均衡、空会话、手数抖动 |
| TensorFlow 相关报错 | 本项目不需要 TensorFlow；不要额外安装 |

---

## 9. 给第一次展示的建议

1. 先演示「推理测试」：选一个目标，比出来，保持半秒；
2. 再演示「采集数据」：说明一帧只是 63 个数字，不是照片；
3. 最后说一句局限：**同条件 99%，换环境会下降**。

---

祝玩得开心。遇到问题先看 `RUN.md`。
