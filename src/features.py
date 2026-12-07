"""★ 特征归一化「单一真源」★

训练 / 采集 / 推理 / 离线回放 / 前端 normalize.ts 必须使用**同一套**归一化逻辑。
任何一处手写第二份，都会出现「训练集 99%、现场 30%」的诡异现象。

归一化公式（与 DESIGN.md §2.2 一致）：

    P' = P_i - P_0                      腕心平移，消除手在画面中的位置影响
    s  = max_i ||P'_i||_2 + eps         尺度归一，消除远近影响
    X  = P' / s                         输出 63 维，顺序 x0,y0,z0, x1,y1,z1, ...

刻意**不做**旋转归一化：结印的朝向本身就是信息（子与丑差在手指折叠方向）。
"""

from __future__ import annotations

import hashlib

import numpy as np

EPS = 1e-6
N_POINTS = 21
DIM = N_POINTS * 3  # 63

# ---------------------------------------------------------------- 拓扑定义
# MediaPipe Hands 的 21 点索引（0=腕，1-4 拇指，5-8 食指 ... 17-20 小指）
WRIST = 0
THUMB_MCP, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP = 5, 5, 9, 13, 17
TIP_NAMES = {
    4: "thumb",
    8: "index",
    12: "middle",
    16: "ring",
    20: "pinky",
}
TIP_CN = {"thumb": "拇指", "index": "食指", "middle": "中指", "ring": "无名指", "pinky": "小指"}

# (起点, 终点, 所属手指分组) —— 与前面 mockup 的 boneColor 分组完全一致
HAND_CONNECTIONS: list[tuple[int, int, str]] = [
    (0, 1, "thumb"), (1, 2, "thumb"), (2, 3, "thumb"), (3, 4, "thumb"),
    (0, 5, "index"), (5, 6, "index"), (6, 7, "index"), (7, 8, "index"),
    (5, 9, "middle"), (9, 10, "middle"), (10, 11, "middle"), (11, 12, "middle"),
    (9, 13, "ring"), (13, 14, "ring"), (14, 15, "ring"), (15, 16, "ring"),
    (13, 17, "pinky"), (17, 18, "pinky"), (18, 19, "pinky"), (19, 20, "pinky"),
    (0, 17, "palm"),
]

# 彩虹骨骼配色（RGB，与前端设计系统一致）
FINGER_RGB: dict[str, tuple[int, int, int]] = {
    "thumb": (255, 138, 0),    # 赤
    "index": (168, 85, 247),   # 紫
    "middle": (34, 197, 94),   # 绿
    "ring": (234, 179, 8),     # 黄
    "pinky": (34, 211, 238),   # 青
    "palm": (143, 160, 181),   # 掌（中性灰）
}


def bgr(rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    """RGB -> OpenCV 的 BGR。"""
    return (rgb[2], rgb[1], rgb[0])


# ---------------------------------------------------------------- 核心算法
def normalize_from_points(points) -> np.ndarray:
    """(21,3) 原始坐标 -> (63,) 归一化向量。

    points 为 MediaPipe 输出的原值：x,y ∈ [0,1]（按画面宽高归一），z 相对腕点。
    """
    pts = np.asarray(points, dtype=np.float32)
    if pts.shape != (N_POINTS, 3):
        raise ValueError(f"期望 shape (21,3)，实际 {pts.shape}")

    rel = pts - pts[WRIST]
    scale = float(np.max(np.linalg.norm(rel, axis=1))) + EPS
    return (rel / scale).reshape(DIM).astype(np.float32)


def landmark_scale(points) -> float:
    """手部尺度（像素或归一化单位）：腕点到最远关键点的距离。"""
    pts = np.asarray(points, dtype=np.float32)
    return float(np.max(np.linalg.norm(pts - pts[WRIST], axis=1))) + EPS


def is_stable(prev, cur, rel_threshold: float = 0.06) -> bool:
    """两帧关键点是否稳定（位移相对手部尺度）。

    用于采集时的稳定性门控：运动模糊造成的坏样本就是这样被挡掉的。
    """
    a = np.asarray(prev, dtype=np.float32)
    b = np.asarray(cur, dtype=np.float32)
    scale = landmark_scale(b)
    max_disp = float(np.max(np.linalg.norm(a - b, axis=1)))
    return (max_disp / scale) < rel_threshold


def to_pixels(points, width: int, height: int) -> np.ndarray:
    """归一化坐标 (21,3) -> 像素坐标 (21,2) int32（绘制与几何告警共用）。"""
    pts = np.asarray(points, dtype=np.float32)
    px = np.empty((pts.shape[0], 2), dtype=np.int32)
    px[:, 0] = np.clip(pts[:, 0] * width, 0, width - 1).astype(np.int32)
    px[:, 1] = np.clip(pts[:, 1] * height, 0, height - 1).astype(np.int32)
    return px


def sample_distance(v1, v2) -> float:
    """两个归一化向量在 63 维上的欧氏距离，用于采集去重。"""
    return float(np.linalg.norm(np.asarray(v1, np.float32) - np.asarray(v2, np.float32)))


# ---------------------------------------------------------------- 双手特征
# 双手结印时，第二只手必须表达在**主手坐标系**里，才能同时满足：
#   保留两手相对位置（子/丑的差别往往就在两手错位上）+ 整体尺度不变。
SECOND_HAND_DIM = DIM            # 63
PAIR_DIM = DIM * 2 + 2           # 128 = 主手 63 + 副手 63 + 2 个元信息


def normalize_pair(primary, secondary=None) -> np.ndarray:
    """双手 -> 128 维定长特征。

    布局：
        [0:63]   主手（画面偏左的那只），按自身腕心 + 尺度归一
        [63:126] 副手，**用主手的原点与尺度**归一（保留相对位置），无副手时全 0
        [126]    has_second（0 / 1）
        [127]    两腕距离 / 主手尺度（无副手时为 0）

    MediaPipe 在两手交叠超过约 35% 时常常只返回一只手（实测见
    two_hands_probe.py），所以「副手缺失」是常态而不是异常 ——
    必须用定长零填充，不能做变长特征。
    """
    p = np.asarray(primary, dtype=np.float32)
    out = np.zeros(PAIR_DIM, dtype=np.float32)
    out[0:DIM] = normalize_from_points(p)

    if secondary is None:
        return out

    s = np.asarray(secondary, dtype=np.float32)
    rel = p - p[WRIST]
    scale = float(np.max(np.linalg.norm(rel, axis=1))) + EPS
    out[DIM:DIM * 2] = ((s - p[WRIST]) / scale).reshape(DIM)
    out[DIM * 2] = 1.0
    out[DIM * 2 + 1] = float(np.linalg.norm(s[WRIST] - p[WRIST])) / scale
    return out


def finger_ratios(points) -> dict[str, float]:
    """各指尖到腕点距离 / 掌宽 —— 用于「精细反馈」（哪根手指没摆对）。

    掌宽用食指根(5)与小指根(17)的距离，比用单点距离稳定。
    """
    p = np.asarray(points, dtype=np.float32)
    p = p - p[WRIST]
    palm = float(np.linalg.norm(p[5] - p[17])) + EPS
    return {name: float(np.linalg.norm(p[tip])) / palm for tip, name in TIP_NAMES.items()}


def describe_against_template(points, template_ratios: dict[str, float], tol: float = 0.15) -> list[str]:
    """对比标准手型模板，给出可读的中文建议。

    这是把「识别演示」升级成「交互**学习**系统」的关键一步：
    用户看到的不是「错了」，而是「无名指再收一点」。
    """
    now = finger_ratios(points)
    advice: list[str] = []
    for name, cur in now.items():
        ref = template_ratios.get(name)
        if ref is None:
            continue
        if cur > ref + tol:
            advice.append(f"{TIP_CN[name]}再收一点")
        elif cur < ref - tol:
            advice.append(f"{TIP_CN[name]}再伸直一点")
    return advice


# ---------------------------------------------------------------- 回归锁
# 固定 21 点，供 Python / JavaScript 双实现做一致性测试（DESIGN.md §5.9）。
# 数值来自一个真实右手的典型姿态（单位：归一化图像坐标）。
GOLDEN_LANDMARKS: list[list[float]] = [
    [0.500, 0.920, 0.000],  # 0  腕
    [0.430, 0.860, -0.020],  # 1  拇指 CMC
    [0.375, 0.800, -0.040],  # 2  拇指 MCP
    [0.345, 0.740, -0.055],  # 3  拇指 IP
    [0.325, 0.685, -0.065],  # 4  拇指尖
    [0.415, 0.700, -0.010],  # 5  食指 MCP
    [0.408, 0.590, -0.015],  # 6  食指 PIP
    [0.404, 0.520, -0.018],  # 7  食指 DIP
    [0.400, 0.462, -0.020],  # 8  食指尖
    [0.498, 0.685, 0.000],   # 9  中指 MCP
    [0.500, 0.560, 0.000],   # 10 中指 PIP
    [0.501, 0.478, 0.000],   # 11 中指 DIP
    [0.502, 0.412, 0.000],   # 12 中指尖
    [0.578, 0.702, 0.012],   # 13 无名指 MCP
    [0.590, 0.618, 0.016],   # 14 无名指 PIP
    [0.598, 0.566, 0.018],   # 15 无名指 DIP
    [0.604, 0.522, 0.020],   # 16 无名指尖
    [0.652, 0.745, 0.026],   # 17 小指 MCP
    [0.672, 0.688, 0.030],   # 18 小指 PIP
    [0.684, 0.652, 0.032],   # 19 小指 DIP
    [0.694, 0.620, 0.034],   # 20 小指尖
]

# 首次运行由 selftest.py 打印后回填，用于锁定算法未被无意改动。
GOLDEN_SHA256 = "f2a69da2f442f8e9b480726e6971deca533c6b6fa3a0a7bd5627c485258229e1"
# 双手特征（128 维）的指纹：以主手为黄金姿态，副手 = 主手右移 0.35 的副本
PAIR_GOLDEN_SHA256 = "d2adf5b46f967d07c92220fa262b55fe6ed712c0bd6964645149b9cea39be4bf"


# 双手黄金用例：副手 = 主手整体右移（模拟「另一只手在右边」）
def golden_pair_secondary() -> list[list[float]]:
    return [[x + 0.35, y, z] for x, y, z in GOLDEN_LANDMARKS]


def golden_pair_vector() -> np.ndarray:
    return normalize_pair(GOLDEN_LANDMARKS, golden_pair_secondary())


def digest(vec) -> str:
    """对归一化向量做稳定指纹（保留 6 位小数后序列化）。"""
    arr = np.round(np.asarray(vec, dtype=np.float64), 6)
    payload = ",".join(f"{v:.6f}" for v in arr).encode()
    return hashlib.sha256(payload).hexdigest()


def golden_vector() -> np.ndarray:
    return normalize_from_points(GOLDEN_LANDMARKS)


# ---------------------------------------------------------------- 自测
def _selftest() -> int:
    v = golden_vector()
    assert v.shape == (DIM,), v.shape
    rel = np.asarray(GOLDEN_LANDMARKS, np.float32) - np.asarray(GOLDEN_LANDMARKS[0], np.float32)
    assert abs(float(np.linalg.norm(v.reshape(-1, 3)[WRIST])) - 0.0) < 1e-9, "腕点应归零"
    assert abs(float(np.max(np.linalg.norm(v.reshape(-1, 3), axis=1))) - 1.0) < 1e-4, "最大半径应为 1"
    assert abs(float(np.max(np.linalg.norm(rel, axis=1))) - landmark_scale(GOLDEN_LANDMARKS)) < 1e-4

    # 平移 / 尺度不变性
    moved = (np.asarray(GOLDEN_LANDMARKS) + np.array([0.13, -0.07, 0.02])).tolist()
    scaled = (np.asarray(GOLDEN_LANDMARKS) * 1.7).tolist()
    assert sample_distance(v, normalize_from_points(moved)) < 1e-5, "平移不变性失败"
    assert sample_distance(v, normalize_from_points(scaled)) < 1e-5, "尺度不变性失败"

    d = digest(v)
    print(f"[features] 维度={DIM}  sha256={d[:16]}...")
    print(f"[features] 手指伸展度: { {k: round(x, 3) for k, x in finger_ratios(GOLDEN_LANDMARKS).items()} }")
    print(f"[features] 建议示例: {describe_against_template(GOLDEN_LANDMARKS, {'ring': 0.6})}")
    if GOLDEN_SHA256 and d != GOLDEN_SHA256:
        print("[features] ⚠ 黄金向量指纹与锁定值不一致（算法被改动过？）")
        print(f"[features]   期望 {GOLDEN_SHA256}\n[features]   实际 {d}")
        return 1
    print("[features] ✅ 黄金向量一致")

    # ---------------- 双手特征 ----------------
    one = normalize_pair(GOLDEN_LANDMARKS, None)
    assert one.shape == (PAIR_DIM,), one.shape
    assert one[DIM * 2] == 0.0, "单手时 has_second 应为 0"
    assert not one[DIM:DIM * 2].any(), "单手时副手块应全 0"

    two = golden_pair_vector()
    assert two[DIM * 2] == 1.0, "双手时 has_second 应为 1"
    assert two[DIM * 2 + 1] > 0.0, "两腕距离应大于 0"
    # 主手块必须与单手法一致 —— 保证「单手向量」是「双手向量」的前缀
    assert sample_distance(two[0:DIM], one[0:DIM]) < 1e-6, "双手特征的主手块应与单手特征一致"

    # 副手必须是「在主手坐标系里」的表达：整体平移不应改变它
    moved_p = (np.asarray(GOLDEN_LANDMARKS) + np.array([0.11, -0.05, 0.0])).tolist()
    moved_s = (np.asarray(golden_pair_secondary()) + np.array([0.11, -0.05, 0.0])).tolist()
    assert sample_distance(two, normalize_pair(moved_p, moved_s)) < 1e-5, "双手特征平移不变性失败"

    dp = digest(two)
    print(f"[features] 双手维度={PAIR_DIM}  sha256={dp[:16]}...")
    print(f"[features]   两腕距离/主手尺度 = {two[DIM * 2 + 1]:.3f}")
    if PAIR_GOLDEN_SHA256 and dp != PAIR_GOLDEN_SHA256:
        print(f"[features] ⚠ 双手黄金指纹不一致：期望 {PAIR_GOLDEN_SHA256} 实际 {dp}")
        return 1
    print("[features] ✅ 双手特征一致")
    return 0


if __name__ == "__main__":
    import console

    console.setup()
    raise SystemExit(_selftest())
