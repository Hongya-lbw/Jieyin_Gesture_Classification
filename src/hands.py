"""MediaPipe 手部关键点封装。

只做一件事：把一帧 BGR 图像变成 (21,3) 关键点 + 左右手 + 置信度。
不训练、不分类 —— 这一层的先验完全来自 MediaPipe 官方预训练模型，
这正是「万级样本问题降为百级样本问题」的关键（DESIGN.md 决策 D2）。

性能取向：默认 model_complexity=0（lite 模型），纯 CPU 下单帧 10~20 ms。
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

import features

# MediaPipe / absl 会把大量 INFO/W0000 日志写到 stderr，淹没真实输出。
# 必须在 import mediapipe 之前设置才生效。
os.environ.setdefault("GLOG_minloglevel", "3")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("GRPC_VERBOSITY", "ERROR")

# 兼容不同 mediapipe 版本的导入路径
try:  # mediapipe 0.10.x 的传统 solutions API，模型内置，离线可用
    import mediapipe as mp

    _HANDS_SOLUTION = getattr(mp, "solutions", None)
    if _HANDS_SOLUTION is not None:
        _HANDS_SOLUTION = _HANDS_SOLUTION.hands
except Exception:  # pragma: no cover
    _HANDS_SOLUTION = None


@dataclass
class HandData:
    """单手检测结果。"""

    points: np.ndarray        # (21,3) 原始坐标（x,y ∈[0,1]，z 相对腕点）
    handedness: str           # "Left" / "Right"
    score: float              # 检测置信度

    @property
    def vector(self) -> np.ndarray:
        """63 维归一化特征（DESIGN.md §2.2）。"""
        return features.normalize_from_points(self.points)

    @property
    def wrist_x(self) -> float:
        """腕点横坐标 —— 双手排序依据。

        刻意不用「手性」排序：实测同一只手贴两次进画面，MediaPipe 有时判
        Right+Right、有时判 Right+Left（见 two_hands_probe --synthetic）。
        手性在双手场景不可靠，用它分槽位会让特征随机对调。
        """
        return float(self.points[features.WRIST][0])

    def ratios(self) -> dict[str, float]:
        return features.finger_ratios(self.points)

    def bbox(self) -> tuple[float, float, float, float]:
        """(x_min, y_min, x_max, y_max)，用于「手太小 / 出画」质量告警。"""
        pts = np.asarray(self.points)
        return (float(pts[:, 0].min()), float(pts[:, 1].min()),
                float(pts[:, 0].max()), float(pts[:, 1].max()))

    def hand_size(self) -> float:
        """手部框的短边占比（0~1），太小说明离得太远。"""
        x0, y0, x1, y1 = self.bbox()
        return float(min(x1 - x0, y1 - y0))


class HandTracker:
    """上下文管理器形式的手部检测器。

    用法::

        with HandTracker() as tracker:
            hands = tracker.process(frame_bgr)
    """

    def __init__(
        self,
        max_hands: int = 2,
        det_conf: float = 0.6,
        track_conf: float = 0.6,
        model_complexity: int = 0,
    ) -> None:
        if _HANDS_SOLUTION is None:
            raise RuntimeError(
                "当前 mediapipe 版本没有 solutions.hands 接口。\n"
                "请确认 seal 环境里装的是 mediapipe 0.10.x，或改用 Tasks API 版本。"
            )
        self.max_hands = max_hands
        self._impl = _HANDS_SOLUTION.Hands(
            static_image_mode=False,          # 视频流模式：使用跨帧跟踪，更快更稳
            max_num_hands=max_hands,
            model_complexity=model_complexity,
            min_detection_confidence=det_conf,
            min_tracking_confidence=track_conf,
        )
        self._closed = False

    # ---------------------------------------------------------- 生命周期
    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        if not self._closed:
            self._impl.close()
            self._closed = True

    # ---------------------------------------------------------- 推理
    def process(self, frame_bgr) -> list[HandData]:
        """返回本帧检测到的手，**按腕点横坐标从左到右排序**。

        为什么按几何排序而不是按置信度/手性：
          1) MediaPipe 返回的顺序本身不保证跨帧稳定，直接取 hands[0] 会在两手间跳；
          2) 手性标签在双手/镜像场景会误判（实测同一只右手贴两次可能判出 Left）；
          3) 按 x 排序是最稳定的确定性约定（左手在左、右手在右，
             "结印时谁在左"本身就是手势的一部分）。
        """
        import cv2

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False          # 小幅加速
        result = self._impl.process(rgb)
        rgb.flags.writeable = True

        if not result.multi_hand_landmarks:
            return []

        hands: list[HandData] = []
        for idx, lm in enumerate(result.multi_hand_landmarks):
            pts = np.array([[p.x, p.y, p.z] for p in lm.landmark], dtype=np.float32)
            label, score = "Unknown", 1.0
            if result.multi_handedness and idx < len(result.multi_handedness):
                cls = result.multi_handedness[idx].classification[0]
                label, score = cls.label, float(cls.score)
            hands.append(HandData(points=pts, handedness=label, score=score))

        hands.sort(key=lambda h: h.wrist_x)
        return hands[: self.max_hands]

    # ---------------------------------------------------------- 工具
    @staticmethod
    def to_pixels(points, width: int, height: int) -> np.ndarray:
        """归一化坐标 -> 像素坐标 (21,2) int32（统一走 features 的实现）。"""
        return features.to_pixels(points, width, height)
