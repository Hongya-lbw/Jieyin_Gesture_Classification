"""部署自检 —— 一条命令回答「这套东西现在能不能用」。

检查项（任一失败返回非 0）：
  1. 环境：Python / numpy / opencv / mediapipe / Pillow 版本，中文字体是否可用
  2. 拓扑：本项目定义的 21 点连线与 MediaPipe 官方的 HAND_CONNECTIONS 是否一致
  3. 特征：黄金向量的平移/尺度不变性与指纹（回归锁）
  4. 绘制：用合成关键点渲染一张骨骼图（不需要摄像头）
  5. 推理：MediaPipe 处理空白帧不崩，返回 0 只手
  6. 摄像头：可选，打开真实摄像头跑 N 帧，报告检测率与单帧耗时

用法：
    python src/selftest.py                 # 1~5
    python src/selftest.py --camera        # 加测摄像头
    python src/selftest.py --camera --camera-index 1
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import drawing  # noqa: E402
import features  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "data" / "_selftest"

_fails: list[str] = []
_warns: list[str] = []


def check(name: str, fn) -> None:
    try:
        detail = fn()
        print(f"  ✅ {name}" + (f" — {detail}" if detail else ""))
    except AssertionError as exc:
        _fails.append(f"{name}: {exc}")
        print(f"  ❌ {name} — {exc}")
    except Exception as exc:  # pragma: no cover
        _fails.append(f"{name}: {type(exc).__name__}: {exc}")
        print(f"  ❌ {name} — {type(exc).__name__}: {exc}")


def section(title: str) -> None:
    print(f"\n【{title}】")


# ---------------------------------------------------------------- 1 环境
def c_env() -> str:
    import cv2
    import mediapipe as mp
    import PIL

    assert sys.version_info[:2] == (3, 12), f"期望 Python 3.12，实际 {sys.version.split()[0]}"
    assert tuple(int(x) for x in np.__version__.split(".")[:2]) < (2, 0), "numpy 应为 1.26.x（mediapipe 0.10.21 要求 <2）"
    detail = (f"Python {sys.version.split()[0]} · numpy {np.__version__} · "
              f"cv2 {cv2.__version__} · mediapipe {mp.__version__} · Pillow {PIL.__version__}")
    if drawing.cjk_available():
        detail += " · 中文渲染 ✅"
    else:
        _warns.append("中文字体不可用，界面会降级为拼音显示")
        detail += " · 中文渲染 ⚠降级"
    return detail


# ---------------------------------------------------------------- 2 拓扑
def c_topology() -> str:
    from mediapipe.python.solutions import hands as mp_hands

    mine = {(a, b) for a, b, _ in features.HAND_CONNECTIONS}
    theirs = {tuple(sorted(p)) for p in mp_hands.HAND_CONNECTIONS}
    mine_norm = {tuple(sorted(p)) for p in mine}
    assert mine_norm == theirs, f"拓扑不一致：我方多 {mine_norm - theirs}，缺少 {theirs - mine_norm}"
    assert len(mine_norm) == 21, f"连线数应为 21，实际 {len(mine_norm)}"
    return f"{len(mine_norm)} 条连线与 MediaPipe 官方一致"


# ---------------------------------------------------------------- 3 特征
def c_features() -> str:
    v = features.golden_vector()
    assert v.shape == (features.DIM,), v.shape
    assert v.dtype == np.float32, v.dtype

    pts = np.asarray(features.GOLDEN_LANDMARKS, dtype=np.float32)
    moved = (pts + np.array([0.13, -0.07, 0.02], dtype=np.float32)).tolist()
    scaled = (pts * 1.7).tolist()
    d_move = features.sample_distance(v, features.normalize_from_points(moved))
    d_scale = features.sample_distance(v, features.normalize_from_points(scaled))
    assert d_move < 1e-5, f"平移不变性失败：{d_move}"
    assert d_scale < 1e-5, f"尺度不变性失败：{d_scale}"

    rat = features.finger_ratios(features.GOLDEN_LANDMARKS)
    assert all(0.3 < x < 3.0 for x in rat.values()), f"手指伸展度异常: {rat}"

    d = features.digest(v)
    assert d == features.GOLDEN_SHA256, (
        f"黄金向量指纹不符\n      期望 {features.GOLDEN_SHA256}\n      实际 {d}\n"
        f"      （若确实要改归一化算法，请同步更新 features.GOLDEN_SHA256 与前端 normalize.ts）"
    )

    # 双手特征（128 维）：单手输入应为定长零填充，双手输入应带 has_second 标记
    one = features.normalize_pair(features.GOLDEN_LANDMARKS, None)
    assert one.shape == (features.PAIR_DIM,), one.shape
    assert one[features.DIM * 2] == 0.0 and not one[features.DIM:features.DIM * 2].any(), \
        "单手输入时副手块必须全 0"
    two = features.golden_pair_vector()
    assert two[features.DIM * 2] == 1.0 and two[features.DIM * 2 + 1] > 0, "双手标记或腕距异常"
    dp = features.digest(two)
    assert dp == features.PAIR_GOLDEN_SHA256, (
        f"双手黄金指纹不符\n      期望 {features.PAIR_GOLDEN_SHA256}\n      实际 {dp}"
    )
    return (f"单手 63 维 · 双手 {features.PAIR_DIM} 维 · 平移/尺度不变 · "
            f"sha256={d[:12]}… / {dp[:12]}…")


# ---------------------------------------------------------------- 4 绘制
def c_draw() -> str:
    import cv2

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    img = np.full((480, 640, 3), 11, dtype=np.uint8)      # #0B0F14
    drawing.panel(img, (0, 0, 640, 130), alpha=0.6)
    drawing.draw_seal_glyph(img, "子", "zi", top_left=(24, 20))
    drawing.text(img, "自检渲染 · 中文与彩虹骨骼", (232, 28), 22, drawing.INK)
    drawing.text(img, "拇指赤 食指紫 中指绿 无名指黄 小指青", (232, 60), 17, drawing.DIM)

    # 把归一化坐标放回画面中间以便观察
    pts = np.asarray(features.GOLDEN_LANDMARKS, dtype=np.float32).copy()
    pts[:, 0] = 0.5 + (pts[:, 0] - 0.5) * 1.1
    pts[:, 1] = 0.45 + (pts[:, 1] - 0.5) * 1.1
    drawing.draw_skeleton(img, pts, thickness=2)
    drawing.draw_hand_box(img, pts, drawing.OK_RGB, label="Right")

    out = OUT_DIR / "landmark_render.png"
    assert cv2.imwrite(str(out), img), f"写图失败: {out}"
    return f"已渲染 {out.relative_to(PROJECT_ROOT)}"


# ---------------------------------------------------------------- 5 推理
def c_blank_frame() -> str:
    import cv2

    from hands import HandTracker

    with HandTracker() as tracker:
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        t0 = time.perf_counter()
        hands = tracker.process(blank)
        ms_cold = (time.perf_counter() - t0) * 1000
        assert hands == [], f"空白帧不应检测到手，实际 {len(hands)}"

        ts = []
        for _ in range(10):
            t = time.perf_counter()
            tracker.process(blank)
            ts.append((time.perf_counter() - t) * 1000)
    return f"空白帧 0 只手；首帧 {ms_cold:.0f} ms（含预热），稳定后 {np.mean(ts):.1f} ms/帧"


# ---------------------------------------------------------------- 6 摄像头
def c_camera(index: int, frames: int) -> str:
    import cv2

    from hands import HandTracker

    backend = cv2.CAP_DSHOW if sys.platform == "win32" else 0
    cap = cv2.VideoCapture(index, backend)
    assert cap.isOpened(), f"打不开摄像头 {index}（被占用？换 --camera-index 试 1）"
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_dir = OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    last = None
    n_hand = 0
    lat = []
    ok_count = 0
    try:
        with HandTracker() as tracker:
            for _ in range(frames):
                ok, frame = cap.read()
                if not ok:
                    continue
                ok_count += 1
                frame = cv2.flip(frame, 1)
                t0 = time.perf_counter()
                hands = tracker.process(frame)
                lat.append((time.perf_counter() - t0) * 1000)
                if hands:
                    n_hand += 1
                    drawing.draw_skeleton(frame, hands[0].points, thickness=2)
                last = frame
    finally:
        cap.release()

    assert ok_count > 0, "摄像头没有返回任何帧"
    if last is not None:
        cv2.imwrite(str(out_dir / "camera_frame.png"), last)

    rate = 100.0 * n_hand / max(1, ok_count)
    detail = (f"{w}x{h} · 读帧 {ok_count}/{frames} · 检测到手 {n_hand} 帧({rate:.0f}%) · "
              f"单帧 {np.mean(lat):.1f} ms")
    if n_hand == 0:
        _warns.append("摄像头可用但没检测到手（正常：无人入镜时应该是 0）。请把手放进画面复测。")
        detail += " ⚠未检测到手（把手放进画面再看）"
    return detail


def main(argv=None) -> int:
    import console

    console.setup()
    ap = argparse.ArgumentParser(description="结印系统部署自检")
    ap.add_argument("--camera", action="store_true", help="加测真实摄像头")
    ap.add_argument("--camera-index", type=int, default=0)
    ap.add_argument("--camera-frames", type=int, default=40)
    args = ap.parse_args(argv)

    print("=" * 64)
    print(" 结印手势识别 · 部署自检")
    print("=" * 64)

    section("1 环境")
    check("依赖版本", c_env)

    section("2 关键点拓扑")
    check("与 MediaPipe 一致", c_topology)

    section("3 特征归一化")
    check("黄金向量回归锁", c_features)

    section("4 绘制")
    check("骨骼与中文渲染", c_draw)

    section("5 推理")
    check("MediaPipe 空白帧", c_blank_frame)

    if args.camera:
        section("6 摄像头")
        check("真实摄像头", lambda: c_camera(args.camera_index, args.camera_frames))
    else:
        section("6 摄像头")
        print("  ⏭ 跳过（加 --camera 开启）")

    print("\n" + "=" * 64)
    if _warns:
        print("⚠ 提示：")
        for w in _warns:
            print(f"   - {w}")
    if _fails:
        print(f"❌ 自检未通过（{len(_fails)} 项）：")
        for f in _fails:
            print(f"   - {f}")
        print("=" * 64)
        return 1
    print("✅ 全部通过 —— 手势识别部分可用了")
    print("=" * 64)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
