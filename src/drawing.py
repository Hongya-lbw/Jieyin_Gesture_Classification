"""绘制层：彩虹骨骼 + 中文 HUD。

中文显示的现实约束：cv2.putText **不支持 CJK**，硬写会得到一串 `???`。
这里用 Pillow 做局部 Alpha 合成（只处理文字那一小块，不整帧转换，避免掉帧）；
没有 Pillow 或找不到中文字体时，自动降级为 ASCII（拼音 id），不会直接崩。

配色与前端设计系统一致：深墨底 (#0B0F14) + 朱红 (#D94A3D) + 米白 (#E9EEF5)。
"""

from __future__ import annotations

import os

import cv2
import numpy as np

import features

# ---------------------------------------------------------------- 中文字体
try:
    from PIL import Image, ImageDraw, ImageFont

    _PIL_OK = True
except Exception:  # pragma: no cover
    _PIL_OK = False

_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msyh.ttc",      # 微软雅黑
    r"C:\Windows\Fonts\msyhbd.ttc",
    r"C:\Windows\Fonts\simhei.ttf",    # 黑体
    r"C:\Windows\Fonts\simsun.ttc",    # 宋体
    r"C:\Windows\Fonts\Deng.ttf",
]
_font_cache: dict[int, object] = {}

INK = (233, 238, 245)
DIM = (147, 162, 180)
MUTE = (94, 107, 124)
SEAL_RGB = (217, 74, 61)
GOLD_RGB = (232, 192, 106)
OK_RGB = (53, 196, 162)
WARN_RGB = (245, 165, 36)


def _font(size: int):
    if not _PIL_OK:
        return None
    if size in _font_cache:
        return _font_cache[size]
    font = None
    for path in _FONT_CANDIDATES:
        if os.path.exists(path):
            try:
                font = ImageFont.truetype(path, size)
                break
            except Exception:
                continue
    _font_cache[size] = font
    return font


def cjk_available() -> bool:
    return _PIL_OK and _font(24) is not None


# ---------------------------------------------------------------- 文字
def text(
    img: np.ndarray,
    s: str,
    org: tuple[int, int],
    size: int = 24,
    rgb: tuple[int, int, int] = INK,
    anchor: str = "lt",
    ascii_fallback: str | None = None,
    shadow: bool = True,
) -> tuple[int, int]:
    """在 img 上写一行文字，返回实际占用的 (宽, 高)。

    anchor: lt 左上 / rt 右上 / ct 顶部居中 / lb 左下
    ascii_fallback: 无 Pillow 时改用 ASCII 文本（cv2.putText）
    """
    color_bgr = features.bgr(rgb)

    # --- 降级：PIL 不可用 ---
    if not _PIL_OK or _font(size) is None:
        label = ascii_fallback if ascii_fallback is not None else _strip_cjk(s)
        scale = max(0.4, size / 34.0)
        (w, h), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        x, y = org
        if anchor.startswith("r"):
            x -= w
        elif anchor.startswith("c"):
            x -= w // 2
        if anchor.endswith("b"):
            y -= h + base
        cv2.putText(img, label, (x, y + h), cv2.FONT_HERSHEY_SIMPLEX, scale, color_bgr, 1, cv2.LINE_AA)
        return w, h + base

    font = _font(size)
    # 先渲染到透明画布，量出真实边界，再定位 —— 这样中文/混排都能对齐
    pad = size
    canvas = Image.new("RGBA", (int(size * (len(s) + 2)) + 2 * pad, size * 3), (0, 0, 0, 0))
    ImageDraw.Draw(canvas).text((pad, pad), s, font=font, fill=(*rgb, 255))
    bbox = canvas.getbbox()
    if bbox is None:
        return 0, 0
    glyph = canvas.crop(bbox)
    arr = np.array(glyph)          # HxWx4, RGB + A
    h, w = arr.shape[:2]

    x, y = org
    if anchor.startswith("r"):
        x -= w
    elif anchor.startswith("c"):
        x -= w // 2
    if anchor.endswith("b"):
        y -= h
    elif anchor.endswith("m"):
        y -= h // 2

    if shadow:                      # 1px 深色阴影，投影上更清楚
        _blend(img, arr[:, :, :3][:, :, ::-1], arr[:, :, 3], x + 1, y + 1, shadow_rgb=(6, 9, 13))
    _blend(img, arr[:, :, :3][:, :, ::-1], arr[:, :, 3], x, y)
    return w, h


def _strip_cjk(s: str) -> str:
    return "".join(ch if ord(ch) < 128 else "?" for ch in s)


def _blend(img, rgb_bgr, alpha, x0, y0, shadow_rgb=None):
    """把 RGBA 局部贴到 BGR 图上（含边界裁剪）。

    shadow_rgb 给定时不贴原色，只留一层压暗的轮廓，用于文字阴影。
    """
    H, W = img.shape[:2]
    h, w = rgb_bgr.shape[:2]
    xs, ys = max(0, x0), max(0, y0)
    xe, ye = min(W, x0 + w), min(H, y0 + h)
    if xe <= xs or ye <= ys:
        return
    a = (alpha[ys - y0:ye - y0, xs - x0:xe - x0].astype(np.float32) / 255.0)[:, :, None]
    region = img[ys:ye, xs:xe].astype(np.float32)
    if shadow_rgb is not None:
        a = a * 0.45
        src = np.array(shadow_rgb, dtype=np.float32)
    else:
        src = rgb_bgr[ys - y0:ye - y0, xs - x0:xe - x0].astype(np.float32)
    img[ys:ye, xs:xe] = (region * (1 - a) + src * a).astype(np.uint8)


# ---------------------------------------------------------------- 面板
def panel(img, rect, rgb=(18, 26, 36), alpha: float = 0.72, radius: int = 12, border=None):
    """半透明圆角面板。"""
    x0, y0, x1, y1 = [int(v) for v in rect]
    H, W = img.shape[:2]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(W - 1, x1), min(H - 1, y1)
    if x1 <= x0 or y1 <= y0:
        return
    roi = img[y0:y1, x0:x1]
    if roi.size == 0:
        return
    color_bgr = np.array(features.bgr(rgb), dtype=np.float32)
    img[y0:y1, x0:x1] = (roi.astype(np.float32) * (1 - alpha) + color_bgr * alpha).astype(np.uint8)
    if border:
        cv2.rectangle(img, (x0, y0), (x1, y1), features.bgr(border), 1, cv2.LINE_AA)


# ---------------------------------------------------------------- 骨骼
def draw_skeleton(img, points, thickness: int = 2, ring: bool = True, dim: float = 1.0) -> None:
    """画 21 点彩虹骨骼（拇指赤、食指紫、中指绿、无名指黄、小指青）。"""
    H, W = img.shape[:2]
    px = features.to_pixels(points, W, H)

    for a, b, group in features.HAND_CONNECTIONS:
        color = features.bgr(features.FINGER_RGB[group])
        if dim < 1.0:
            color = tuple(int(c * dim) for c in color)
        cv2.line(img, tuple(px[a]), tuple(px[b]), color, thickness, cv2.LINE_AA)

    if ring:
        for idx in range(len(px)):
            group = _finger_of(idx)
            color = features.bgr(features.FINGER_RGB[group])
            if dim < 1.0:
                color = tuple(int(c * dim) for c in color)
            r = 5 if idx == features.WRIST else 3
            cv2.circle(img, tuple(px[idx]), r + 1, (12, 18, 26), -1, cv2.LINE_AA)
            cv2.circle(img, tuple(px[idx]), r, color, -1, cv2.LINE_AA)


def _finger_of(idx: int) -> str:
    if idx == 0:
        return "palm"
    if 1 <= idx <= 4:
        return "thumb"
    if idx <= 8:
        return "index"
    if idx <= 12:
        return "middle"
    if idx <= 16:
        return "ring"
    return "pinky"


def draw_hand_box(img, points, color_rgb=OK_RGB, label: str | None = None, ascii_fallback: str | None = None):
    """手部包围框（用于「手太小 / 出画」的直观提示）。"""
    H, W = img.shape[:2]
    px = features.to_pixels(points, W, H)
    x0, y0 = px[:, 0].min(), px[:, 1].min()
    x1, y1 = px[:, 0].max(), px[:, 1].max()
    pad = 14
    cv2.rectangle(img, (x0 - pad, y0 - pad), (x1 + pad, y1 + pad), features.bgr(color_rgb), 1, cv2.LINE_AA)
    if label:
        text(img, label, (x0 - pad, y0 - pad - 6), 18, color_rgb, anchor="lb", ascii_fallback=ascii_fallback)


# ---------------------------------------------------------------- 常用大字
def draw_seal_glyph(img, cn_char: str, ascii_fallback: str, top_left=(28, 22)) -> None:
    """左上角大号目标印（屏幕上的「子」）。"""
    x, y = top_left
    panel(img, (x - 12, y - 10, x + 190, y + 128), alpha=0.42, radius=14)
    text(img, cn_char, (x + 4, y), 84, INK, anchor="lt", ascii_fallback=ascii_fallback.upper())
    text(img, ascii_fallback.upper(), (x + 6, y + 100), 20, DIM, anchor="lt")


def draw_badge(img, s: str, org, rgb, size: int = 20, ascii_fallback: str | None = None) -> None:
    """状态胶囊标签。"""
    x, y = org
    w, h = text(img, s, (x, y), size, rgb, ascii_fallback=ascii_fallback)
    cv2.rectangle(img, (x - 8, y - 5), (x + w + 8, y + h + 5), features.bgr(rgb), 1, cv2.LINE_AA)
