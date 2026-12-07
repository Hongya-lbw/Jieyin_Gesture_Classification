# 手势识别部分 · 部署与使用

已完成：**环境搭建 + 21 点关键点提取 + 特征归一化 + 采集工具 + 实时预览**。
下一步（第二阶段）才是模型训练。

---

## 1. 环境结论

### 1.1 为什么新建环境

本机原有 **21 个 conda 环境**，逐个探测结果：**没有一个能直接用** ——

| 检查项 | 结论 |
|---|---|
| `mediapipe` | 21 个环境**全部没有**（本项目唯一的核心依赖） |
| `tensorflow` | 21 个环境**全部没有** |
| Python 版本 | 多数是 3.10.20，少数 3.11/3.12，可用性本身不是问题 |

复用现有环境还有一个真实风险：`PP-OCR`（py3.12，protobuf 7.34）如果装进 mediapipe，
protobuf 会被降到 4.25，**直接搞坏 PP-OCR**。所以按「没有就新建」的规则处理。

### 1.2 建好的环境

| 项 | 值 |
|---|---|
| 环境名 | **`seal`** |
| 路径 | `C:\Users\13626\.conda\envs\seal` |
| Python | 3.12.16 |
| numpy | 1.26.4 |
| opencv | 4.11.0.86（含 contrib） |
| mediapipe | 0.10.21 |
| pillow | 11.3.0 |

### 1.3 两个踩过的坑（会复现，务必看）

**坑一：Smart App Control 拦截新版二进制**

本机 `VerifiedAndReputablePolicyState = 1`，即 Windows「智能应用控制」处于**强制模式**，
只放行有信誉记录或已签名的二进制。实测：

- 第一次 `pip install mediapipe opencv-python pillow`（无版本约束）装成了
  numpy **2.5.5** + opencv **5.0.0.93**，导入 numpy 直接失败：
  `ImportError: DLL load failed while importing _umath_linalg`，
  换 `conda run` 后错误信息更明确：**「应用程序控制策略已阻止此文件」**。
- 对照：本机另外三个环境里的 numpy 2.4.1 / 2.4.4 / 2.4.3 都能正常导入。

**结论：不是环境坏了，是新版本还没积累信誉。** 对策是把版本锁到已被系统放行的区间
（见 `requirements.txt`），而不是去关系统安全策略。

**坑二：mediapipe 0.10.21 要求 numpy<2**

`pip install mediapipe==0.10.21 numpy==2.x` 会报 `ResolutionImpossible`。
这两条约束一起把版本钉死成 `numpy 1.26.4 + mediapipe 0.10.21`，正好是本机能跑的组合。

**坑三：控制台是 GBK，emoji 会崩**

Windows 控制台默认代码页 936（GBK），直接 `print("✅")` 会抛
`UnicodeEncodeError: 'gbk' codec can't encode character '\u2705'`。
已在 `src/console.py` 里统一处理（reconfigure stdout 为 UTF-8 + 切控制台代码页到 65001），
每个入口脚本开头都会调用，**你不需要手动设 `PYTHONIOENCODING`**。

---

## 2. 三步验证（部署是否成功）

```powershell
conda activate seal
cd D:\Code2\Hand_gesture

# ① 全项自检（不开摄像头也能过）
python src/selftest.py

# ② 带摄像头自检（会打开摄像头读 40 帧）
python src/selftest.py --camera

# ③ 实时预览（21 点彩虹骨骼，按 Q 退出）
python src/infer.py
```

`selftest.py` 的检查项：

| # | 检查 | 上一次结果 |
|---|---|---|
| 1 | 依赖版本 + 中文渲染 | ✅ Python 3.12.16 · numpy 1.26.4 · cv2 4.11.0 · mediapipe 0.10.21 · Pillow 11.3.0 |
| 2 | 关键点拓扑与 MediaPipe 官方一致 | ✅ 21 条连线完全一致 |
| 3 | 黄金向量回归锁 | ✅ 63 维 · 平移/尺度不变 · sha256=f2a69da2f442… |
| 4 | 骨骼与中文渲染 | ✅ `data\_selftest\landmark_render.png` |
| 5 | MediaPipe 空白帧不崩 | ✅ 0 只手，稳定后 10.3 ms/帧 |
| 6 | 真实摄像头 | ✅ 640x480 · 读帧 40/40 · 10.4 ms/帧 |

> 第 6 项显示「检测到手 0 帧」是**正常的**：镜头前没有人。把手放进画面就会变。

---

## 3. 采集数据（对应 DESIGN.md §2.5）

### 3.1 网页版（推荐，孩子自己就能用）

**双击 `采集数据.bat`** → 浏览器自动打开 `http://127.0.0.1:8765`。

> `采集数据.bat` 会自动选择解释器：`.venv` → `SEAL_PYTHON` → `~/.conda/envs/seal` →
> PATH 里的 `python` → `py -3.12`，并实际导入 `mediapipe.python.solutions.hands` 验证。
> 不再写死某台电脑的 conda 路径，也不会误用没有 `solutions` 接口的新版 mediapipe。

界面构成：

| 区域 | 内容 |
|---|---|
| 实时画面 | Python 推来的 MJPEG 流（已画好彩虹骨骼 + 手框），左上是目标印大字 |
| 门控环 + 状态 | 「正在采集 / 手不稳 3/5 / 看不太清，光再亮一点 / 请用右手」 |
| 本轮进度 | 大数字 `count / target`、进度条、**还需约 N 秒** |
| 采集条件 | 光照背景（desk_day / desk_night / wall / cluttered）+ 距离（near/mid/far）+ 目标帧数 |
| 门控四灯 | 检测到手 · 连续稳定 · 质量达标 · 正在写入 —— **全绿才落盘** |
| 类别网格 | 12 地支印 + 无，角标显示该类别**全库累计帧数**，达标的变绿 |
| 串行计划 | 选 `mvp`/`full` → 按协议自动跑完「类别 × 条件」 |
| 数据质检 | 一键跑全部质检项，直接给出哪项不过 |

快捷键：`1`–`9` 切类别、`空格` 暂停/继续。

**为什么门控要显示成四个灯**：以前只有一个「正在采集…」，手一直在动时进度条不动，
使用者不知道是哪个条件没过。现在能直接看到卡在「连续稳定 2/5」。

### 3.2 桌面版（备用，或不想开浏览器时）

```powershell
conda activate seal
cd D:\Code2\Hand_gesture

python src/collect.py --label zi --target 120 --bg-tag desk_day
python src/collect.py --plan mvp          # 4类 × 2条件，一条命令跑完
```

桌面版按键：`Q`/`Esc` 退出、`P` 暂停、**`1`–`9` 直接切类别（不用退出重开）**。

### 3.3 采集计划（把协议写进程序）

| 计划 | 内容 | 步数 |
|---|---|---|
| `mvp` | 子/丑/寅/无 × (desk_day, desk_night) | 8 |
| `full` | 12 印 × desk_day | 12 |

排序是**条件在外层、类别在内层**：一个灯光下把 4 个类别采完，再换下一个条件 ——
现场只需开关一次灯，而不是每采一个印换一次光。

### 3.4 采完必跑质检

```powershell
python src/dataset.py check       # 不过不训练
python src/dataset.py progress    # 各类进度一览
python src/dataset.py merge       # 合并到 data/merged.csv
```

质检项与阈值（DESIGN.md §2.6）：类别均衡 ≤1.5、每类 ≥3 个 session、缺失值 0、
坐标范围 ≥99%、重复率 ≤5%、采集量达标、条件覆盖 ≥2 种。

### 3.5 产物与约定

产物：`data/raw/session_YYYYMMDD_HHMMSS_<label>/samples.csv` + `meta.json`
（CSV 共 **136 列**：10 列元数据 + 主手 63 列 + 第二只手 63 列，存的是**原始坐标**）

- **每次开始采集都新建 session** —— 这是「按会话分组切分」的基础，同一盏灯、
  同一面墙的帧不会同时出现在训练集和测试集里（DESIGN.md §3.4）
- **0 帧的会话会删掉空 CSV**、保留 `meta.json`，不污染进度统计

---

### 3.6 双手支持（重要，先说结论）

代码原本写死 `max_hands=1`，现在默认 **2**（`--max-hands 1` 可改回）。但先看实测：

```powershell
python src/two_hands_probe.py --synthetic   # 合成重叠实验
python src/two_hands_probe.py --camera 150  # 真人实测（**关键**）
```

**实测结论一：两手交叠超过约 35%，MediaPipe 就只返回一只手。**

| 两手重叠比例 | 检测到手数 |
|---|---|
| 0% / 20% / 35% | 2 ✔ |
| 50% / 65% / 80% | **1** ✘ |

**实测结论二：手性标签在双手场景不可靠。** 同一只右手贴两次进画面，
有时判 `Right+Right`、有时判 `Right+Left`。所以代码**不用手性给两只手分槽位**，
而是按**腕点横坐标从左到右排序**（`HandTracker.process` 已改成这个约定）。

### 这意味着什么

| 情况 | 结果 |
|---|---|
| 你的印两手**分开**（中间看得见缝） | 大概率拿到 2 只，可做双手特征 |
| 你的印两手**掌心相贴/交叠**（动漫原样） | 大概率只拿到 1 只 —— MediaPipe 的物理限制 |

**所以先跑 `--camera` 实测**，输出会直接给建议：双手检测率 ≥80% 可做双手；
40~80% 要两手分开些；<40% 建议改「单手简化结印」并在展板里讲清这个取舍
（这本身就是一个很好的技术说明点）。

### 数据怎么记（无论检测到几只都不会丢）

CSV 是**定长 136 列**：主手一定写进 `x0..z20`，第二只手写进 `x2_0..z2_20`
（没有就留空），另记 `hand_count / handedness2 / det_score2`。特征层有两种表示：

| 表示 | 维度 | 说明 |
|---|---|---|
| `features.normalize_from_points` | 63 | 单手，**未变**，旧数据与旧黄金向量仍有效 |
| `features.normalize_pair` | 128 | 主手 63 + 副手 63（**用主手坐标系表达**，保留两手相对位置）+ has_second + 腕距 |

**采集门控对「手数抖动」的处理（设计修正过一版，重要）**

MediaPipe 在两手靠得近时会时好时坏地只返回一只手（实测重叠 >35% 就退化）。
所以手数在 1/2 之间抖是**常态**，不是异常。

> **曾经的错误做法**：手数与本轮基准不同就不存盘。
> 结果快速抖动时几乎每帧都被拦掉，**根本采不到数据**；而且按序号比对关键点时
> 手数一变就换了"同一只手"的去处，位移突然变大，稳定性计数也被清零 —— 双重卡死。

现在的做法：

| 机制 | 作用 |
|---|---|
| **手数平滑** | 最近 `count_vote_k=9` 帧取**多数票**得到 `effective_count`，1~2 帧的抖动被吸收 |
| **腕点最近邻配对** | 稳定性判定改为「按腕点把本帧的手和上一帧的手配对」，只在**同一只手**之间比位移；手数变化不再打断稳定链 |
| **多数票优先（软跳过）** | 本帧手数 ≠ 多数票时跳过本帧（状态显示"手数抖动"），**但稳定计数不清零**，下一帧继续 |
| **抖动只提示不拦截** | 抖动比例 >30% 时给一条蓝色提示（hint），存盘照常 |
| **原始手数全部入库** | 每帧的 `hand_count` 都写进 CSV，采集阶段不做取舍判断 |

**设计原则：采样阶段宁可多存、标注清楚，也不要现场把使用者卡死。**

实测三种抖动场景（120 帧、`stable_frames=5`）：

| 场景 | 改动前 | 改动后 |
|---|---|---|
| ① 逐帧 1/2 交替（最坏） | **0 帧** | **114 帧** ✔ |
| ② 每 5 帧掉 1 帧 | 0 帧 | 93 帧 ✔ |
| ③ 全程稳定 2 只 | 116 帧 | 116 帧 |

数据质量由**事后质检**兜底，而不是现场拦截：

```
⚠ 手数一致性: 丑 2只占54%；子 2只占100%；抖动严重的类别：丑(54%)，建议两手分开些补采
```

`dataset check` 会按类统计手数分布，把抖动严重的类挑出来（阈值 80%），
让你有针对性地补采或调整姿势。

---

## 4. 真实检测链路验证（没有摄像头/没人时用）

```powershell
# 扫描一个图片目录，统计有多少张检测到手，并把最好的那张画上骨骼
python src/verify_images.py --dirs "$env:USERPROFILE\Desktop" --limit 250
```

上一次实测输出：

```
[verify] 扫描 27 张图片，检测到手 1 张（3.7%）
[verify] 单帧平均 11.5 ms / P95 20.8 ms
[verify] ✅ 真实检测成功：Boreas618.jpg
[verify]    手性=Right score=0.839 手框短边=0.405
[verify]    图像 338x338 -> 21 点 -> 63 维特征 (前 6 维 [0.0, 0.0, 0.0, -0.153, -0.126, -0.084])
[verify]    手指伸展度 {'thumb': 1.8, 'index': 2.48, 'middle': 2.63, 'ring': 2.48, 'pinky': 2.15}
[verify]    已保存标注图: data\_selftest\detected_hand.png
```

这一条证明了完整链路是通的：**图像 → MediaPipe 21 点 → 归一化 63 维 → 可落盘特征**，
且腕点已正确归零（前三维全 0）。

---

## 5. 性能实测

| 指标 | 实测 | 设计目标 |
|---|---|---|
| MediaPipe 单帧（640×480，lite 模型） | **10.3 ~ 10.4 ms** | ≤ 20 ms |
| 端到端吞吐（`infer.py --no-window`） | 23.8 FPS | ≥ 25 FPS ⚠ 略低 |
| 特征归一化 | < 0.1 ms | < 0.05 ms |

端到端 23.8 FPS 低于设计目标，瓶颈在**摄像头采集**（DirectShow 读帧约 30 FPS + 单线程读帧阻塞），
不是模型：MediaPipe 单帧只占 10.4 ms（理论上限约 96 FPS）。
若要提速，下一版可把读帧与推理拆到两个线程（DESIGN.md §4.1「只处理最新帧」）。

---

## 6. 文件说明

```
Hand_gesture/
├─ 采集数据.bat          ★ 双击启动网页采集台
├─ src/
│  ├─ seals.py          12 地支印的 id↔汉字映射（CSV/文件名只用 ASCII id）
│  ├─ features.py       ★ 归一化单一真源 + 21 点拓扑 + 彩虹配色 + 黄金向量回归锁
│  ├─ hands.py          MediaPipe 封装（HandTracker / HandData）
│  ├─ drawing.py        彩虹骨骼 + 中文 HUD（无 PIL/字体时自动降级为拼音）
│  ├─ console.py        控制台 UTF-8 修正（Windows GBK 坑）
│  ├─ collect.py        采集核心：Gate 门控类 / SessionWriter / 计划 / 桌面界面
│  ├─ server.py         ★ 网页版采集服务（MJPEG + JSON API）
│  ├─ dataset.py        ★ 质检 check / 进度 progress / 合并 merge
│  ├─ infer.py          实时预览 + TFLite 分类器（模型可缺省，自动识别 63/128 维输入）
│  ├─ verify_images.py  用图片验证真实检测链路
│  ├─ two_hands_probe.py ★ 双手检测诊断（合成重叠实验 + 真人实测）
│  └─ selftest.py       部署自检（6 项，含双手特征回归锁）
├─ web/
│  ├─ studio.html       ★ 采集 + 推理工作台（默认首页，由 server.py 提供）
│  ├─ collector.html    旧版采集台（保留兼容）
│  ├─ recognize.html    旧版识别页（保留兼容）
│  └─ mockup/frontend-mockup.html   设计原型（静态，仅看视觉）
├─ data/
│  ├─ raw/              采集数据（每个 session 一个目录）
│  └─ _selftest/        自检产物（**不参与训练**）
├─ models/              第二阶段：seal_mlp.tflite / labels.json / norm_stats.json
├─ requirements.txt     已验证的识别阶段依赖（锁版本，勿随意升级）
├─ requirements-train.txt  第二阶段依赖（尚未安装验证）
└─ DESIGN.md            系统设计文档
```

### 架构说明：为什么网页版不让浏览器跑 MediaPipe

| 方案 | 问题 |
|---|---|
| 浏览器跑 MediaPipe + 下载 CSV | 归一化要再写一份 `normalize.ts`（多一处不一致风险）；CSV 只能落到「下载」文件夹，还得手工搬进 `data/raw/`；要下载 ~20 MB wasm + 模型 |
| **Python 跑推理 + 浏览器当控制台**（本方案） | 归一化仍只有一份实现；CSV 直接写进正确目录；摄像头走 DirectShow 更稳；离线可用 |

代价：网页版必须开着这个 Python 服务（`采集数据.bat` 启动，关窗口即停止）。

---

## 7. 已知限制（写进答辩里的诚实清单）

| 项 | 现状 |
|---|---|
| 分类器 | **已有 63 维 MLP**（`models/seal_mlp.npz`，参数 17.3 K）。`infer.py` 会自动加载并显示印名。 |
| 训练后端 | 本机 **Smart App Control 拦截了 TensorFlow 二进制**，无法导出 TFLite；改用 scikit-learn 训练 + 纯 numpy 前向（产物 `.npz`）。换到不拦截的机器可 `python src/train.py --backend tf` 产出同结构 TFLite。 |
| 摄像头实测 | 只有「读帧正常 + 空白帧 0 手」的证据；**真人比划的检测率待你把手放进画面后复测**。 |
| 双手 | **已支持检测 2 只手**（默认 `--max-hands 2`），但 MediaPipe 在两手交叠 >35% 时只返回 1 只；**真人结印姿势的实际检出率必须自己跑 `two_hands_probe --camera` 确认**。 |
| 手性 | 双手场景不可靠（实测），代码已改为按腕点 x 排序，不依赖手性。`--canonical-hand` 只在单手时生效。 |
| 端到端 FPS | 23.8（桌面引擎），略低于 25 目标，瓶颈在采集而非模型。 |
| 识别精度 | 同条件测试集 **99.1%**（macro-F1 0.991，基线逻辑回归 97.4%）；「无」类召回 89%，其余 13 类 100%。**但切分是逐类分层、只有一种背景**，这个数字偏乐观，不能当跨条件/实机口径。 |
| 网页版实测范围 | 已验证：页面/状态接口/开始·暂停·停止·计划/质检/MJPEG 出流。**未验证：真人比划时的落盘效果**（本机镜头前无人）。 |
| 网页版依赖服务 | 必须开着 `采集数据.bat` 或 `python src/server.py`；关掉窗口网页就断流。 |
| **同一摄像头只能有一个实例** | 两个 `server.py`（或 server + infer/collect）同时开会争用摄像头，实测表现为**帧率掉到 ~1 FPS**（MediaPipe 单帧仍正常 12 ms），不是代码问题。排查：`Get-CimInstance Win32_Process -Filter "Name='python.exe'"` 看是否有多个 `src\server.py`。 |
| 双手的真实检出率 | **未测**。只做了合成重叠实验（>35% 重叠退化为 1 只手）。你的实际结印姿势能检出几只，必须自己跑 `two_hands_probe --camera`。 |
| 双手的性能代价 | **未测**。`max_hands=2` 的单帧耗时还没能在独占摄像头的情况下干净地量出来（上一次测量被摄像头争用污染）。 |

---

## 8. 故障排查：为什么会「服务已断开」

**先说结论**：网页只是个壳，摄像头、推理、写 CSV 全在 Python 服务里。
**服务一停，网页必然显示断开** —— 这不是"本地程序不稳定"，是架构决定的。
另外，这个服务不是守护进程：它就是双击 `采集数据.bat` 开出来的那个黑窗口，关掉就没了。

按发生概率排列的真实原因：

| 原因 | 现象 | 怎么确认 |
|---|---|---|
| **① 黑窗口被关掉** | 立刻断开，不再恢复 | 看任务栏还有没有那个窗口 |
| **② 服务进程崩溃** | 断开，窗口可能已消失 | 看 `data\_logs\server_*.log` 最后几行 |
| **③ 两个实例抢同一端口** | **页面时好时坏、忽断忽连** | `Get-NetTCPConnection -LocalPort 8765 -State Listen` 看 PID |
| **④ 电脑休眠 / 锁屏** | 唤醒后短暂断开 | 等几秒自动恢复即可 |
| **⑤ 服务返回了非法 JSON**（已修） | **一点「开始采集」就显示断开，但黑窗口一切正常、日志无异常** | 浏览器 F12 → Console 看到 `Unexpected token 'N'`；`curl http://127.0.0.1:8765/api/state` 里出现 `"eta": NaN` |
| **⑥ mediapipe 没有 solutions.hands** | 服务启动后摄像头能开，但识别线程立刻退出 | 黑窗口/日志出现 `当前 mediapipe 版本没有 solutions.hands 接口`；多半是启动脚本选到了 Python 3.13 或新版 mediapipe。`采集数据.bat` 现在会实际导入校验；也可 `set SEAL_PYTHON=...\python.exe`，确保 Python 3.12 + mediapipe 0.10.21 |

### ⑤ 的成因（2026-11-18 修复）

`/api/state` 在会话刚开始（0 帧）时 `eta_seconds()` 返回 `nan`，Python 的
`json.dumps` 会把它原样写成裸 `NaN` —— **这不是合法 JSON**，浏览器 `JSON.parse`
直接抛错。旧前端把这个解析异常当成「连接失败」，连续 3 次就弹「采集服务已停止」，
于是出现「程序明明在跑，页面却总说服务断开」的假象。

排查时容易误判：`json.loads` 默认**容忍** `NaN`，所以 Python 这边一路正常，
只有浏览器会报错。

已修：
- `eta` 无法估算时输出 `null`（以前是 `nan`）；
- 所有 JSON 响应出口统一清洗非有限浮点数，并 `allow_nan=False` 兜底；
- 前端把「连不上」和「响应内容坏了」分开处理，后者不再弹断线遮罩。

### ③ 是最隐蔽的一个，也是曾经真实发生的

Windows 的 `SO_REUSEADDR` 语义和 Linux 不同 —— 已实测确认：
**两个进程可以同时成功绑定同一端口**。于是两个 `server.py` 会同时"占有" 8765，
连接被系统随机分给其中一个；关掉其中一个，另一半连接就断，页面表现为
「时好时坏 / 突然断开」。同理，两个实例还会抢摄像头，帧率掉到 1 FPS。

### 已经做了哪些加固

| 加固 | 说明 |
|---|---|
| **端口被占自动顺延** | 8765 绑不上就依次试 8766…8774，并把浏览器打开到**实际端口**；绝不因为端口问题拒绝启动（不做「探测到已有实例就不启动」的单实例保护——误判一次就会把人彻底挡在门外） |
| **断线判定不再是瞬时** | 前端连续 **3 次请求失败**才判定断开；单次抖动不打扰 |
| **断开判定只认网络失败** | HTTP 报错或响应不是合法 JSON 时，只在页面提示「服务仍在运行」，不再误弹断线遮罩 |
| **响应永远合法** | 服务端出口把 `nan/inf` 清洗成 `null`，`json.dumps(allow_nan=False)` 兜底，避免浏览器解析失败 |
| **断开时给「怎么办」** | 不再只显示"服务已断开"，而是遮罩 + 三步排查 + 「立即重连 / 刷新页面」按钮 |
| **自动恢复** | 服务重新启动后，页面自动重连并自动重挂视频流，不需要手动刷新 |
| **视频流退避重连** | 1.5s 起、最长 8s，离线期间不空转重试 |
| **日志落盘** | `data\_logs\server_YYYYmmdd_HHMMSS.log`：启动、摄像头打开、采集开始/结束、异常、退出原因 |
| **视频流空转保护** | 摄像头没出帧时 `sleep`，避免 100% CPU 空转反过来饿死采集线程（曾经踩过） |

### 自查命令

```powershell
# 有没有两个实例 / 端口被谁占着
Get-NetTCPConnection -LocalPort 8765 -State Listen | Select-Object LocalPort,OwningProcess
Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Select-Object ProcessId,CommandLine

# 看最近的服务日志
Get-ChildItem D:\Code2\Hand_gesture\data\_logs\*.log | Sort-Object LastWriteTime -Desc |
  Select-Object -First 1 | Get-Content -Tail 20
```

> ⚠️ **改动代码后必须重启服务**。Python 进程跑的是启动那一刻的代码，
> 改完文件不重启，网页用的还是旧逻辑（这也是「明明改了却没生效」的常见原因）。

---

## 9. 训练与识别（已完成第一轮）

**2026-11-18 已完成**：13 类 × 120 帧。两条训练路线都跑通，结果基本持平：

| 路线 | 命令 | 产物 | 测试集 |
|---|---|---|---|
| scikit-learn（`seal` 环境，CPU） | `python src/train.py` | `models/seal_mlp.npz`（63 维） | 99.1% · macro-F1 0.9914 |
| PyTorch（带 CUDA 的环境，RTX 5090） | `...clip_5090\python.exe src/train_torch.py --dropout1 0.10 --dropout2 0.05` | `models/seal_mlp_torch.npz`（128 维，BN 已折叠） | 99.1% · macro-F1 0.9916 |

- 默认推理用标准产物 `seal_mlp.npz`；想换 torch 版：`python src/infer.py --model seal_mlp_torch.npz`
- torch 版按 DESIGN §3.2 的原始结构（BN + Dropout）训练，Dropout 需从 0.30/0.20 降到
  **0.10/0.05**，否则在千级样本上欠拟合（实测测试精度会掉到 96%）
- 两条路线的 numpy 前向都与训练端逐条一致（一致率 1.0000）
- TensorFlow 仍被 Smart App Control 拦截，**TFLite 产物暂不可得**；`.npz` 路线功能等价

### 9.1 网页工作台（采集 + 实时识别）

启动服务后打开 **`http://127.0.0.1:8765/`** —— 新版工作台，顶栏切换两个模式：

| 模式 | 能做什么 |
|---|---|
| **采集数据** | 类别网格、条件/目标帧数、开始·暂停·结束、门控灯、进度、串行计划、数据质检 |
| **推理测试** | 实时手印、置信度、Top-3；目标挑战（选一个印，比出来保持约半秒得分） |

旧版页面仍保留：`/collector.html`（采集）、`/recognize`（识别），方便对照。
工作台的推理模式**不需要先点「开始采集」**，打开页面即可。

补充说明：

| 项 | 说明 |
|---|---|
| 多帧投票 | 后端对最近 5 帧多数投票，页面显示「稳定 x/5」 |
| 模型切换 | `python src/server.py --model seal_mlp_torch.npz`（128 维）；默认为 `seal_mlp.tflite`，不存在时自动读同名 `.npz` |
| 状态接口 | `/api/state` 的 `recognition`：`ready / label / label_cn / confidence / stable / top3 / error` |
| 摄像头字段 | `/api/state` 的 `camera`：`index / backend / blank` |

注意事项：

- 摄像头同一时间只能给一个程序用：**不要同时开 `infer.py` 和网页服务**。
- 画面若是灰色、中间带锁的占位图，是**摄像头隐私挡板/驱动占位**，不是页面故障；打开挡板即可。
- 摄像头现在会**自动探测**：启动时依次试 0–3 号设备 × DSHOW/MSMF，优先选有真实画面的；
  全都像占位图时选方差最大的，并在 `camera.blank` 里标记，页面会弹出橙色提示。
- 页面右上角「**换个摄像头**」按钮 → `POST /api/camera/next`，运行中切换设备/后端，不用重启。
- 仍不行时指定后端：`python src/server.py --camera-backend msmf`（或 `dshow`）`--camera 1`。
- 全灰的常见原因：隐私挡板关闭、Windows「设置 → 隐私 → 相机」关闭、被会议软件占用、
  默认设备是虚拟摄像头。可以先开系统「相机」App 验证硬件是否正常。
- 模型缺失时页面顶部会显示「模型未就绪」和具体原因，不会影响采集功能。
- **换模型/重新训练后要重启服务**：模型只在采集线程启动时加载一次。

之后要提升可信度的补采/重训流程：

1. **先跑 `python src/two_hands_probe.py --camera 150`**，确认你的结印姿势能检出几只手的
2. 双击 `采集数据.bat`，**每类补到 ≥3 个会话、至少再补一套背景/光照**（否则测试精度只是冒烟值）
3. `python src/dataset.py check` 全绿（允许 warn）
4. 补训练依赖（**本机不要装 TensorFlow**）：
   `pip install -r requirements-train.txt -i https://pypi.tuna.tsinghua.edu.cn/simple`
   —— 本机 Smart App Control 拦截 TF 的 `_pywrap_tf_session.pyd`，而且装 TF 会把
   `ml_dtypes` 降到 0.3.2，连带弄坏 mediapipe / jax。`requirements-train.txt` 现在只含
   `scikit-learn` + `pandas`；TF 只在不受策略限制的机器上才装，并用 `--backend tf`。
5. 训练：`python src/train.py`
   —— 读取 `data/raw` → 切分（每类 ≥3 会话才是真正的按会话分组，否则逐类分层，
   这个缺陷会明确写进 `models/metrics.json` 的 `caveats`）→ 增广 ×3 →
   同时训练 63 维 / 128 维两套 → 按验证集选一套 → 导出 `models/`
6. 实时识别：`python src/infer.py`
   （自动按模型输入维度选 63/128 特征，并从 `norm_stats.json` 读回训练时的标准化参数）
7. 训练报告：`models/metrics.json`（逐类召回/混淆矩阵/坏例）、`models/confusion.png`、
   `models/history.json`（训练曲线）
