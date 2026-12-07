"""双手检测诊断工具。

两个模式：

1) `--synthetic`：**合成重叠实验**。把同一只手贴两次、逐步加大重叠，
   测出「两手靠近到多近，MediaPipe 就分不开了」。这近似结印时两手交叠的难点。

2) `--camera N`：**真人实测**。摄像头跑 N 帧，回答关键问题：
   你摆的结印姿势，究竟有多少帧能被识别成「两只手」？
   会保存样本图到 data/_selftest/twohands/。

结论决定技术路线：
  * 双手检测率高  -> 可以做双手特征，结印保持动漫原样
  * 双手检测率低  -> 只能做「单手简化结印」，或换检测方案（详见输出建议）

用法：
    python src/two_hands_probe.py --synthetic
    python src/two_hands_probe.py --camera 150
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import console  # noqa: E402
import drawing  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "data" / "_selftest" / "twohands"


# ---------------------------------------------------------------- 合成实验
def find_one_hand_image() -> Path | None:
    """在常见位置找一张能检测到手的图片，用于合成实验。"""
    import cv2
    import mediapipe as mp

    roots = [Path.home() / "Desktop", Path.home() / "Pictures", Path.home() / "Downloads",
             PROJECT_ROOT / "data" / "_selftest"]
    exts = {".jpg", ".jpeg", ".png"}
    with mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=1,
                                  model_complexity=0) as h:
        for root in roots:
            if not root.exists():
                continue
            for p in root.rglob("*"):
                if p.suffix.lower() not in exts:
                    continue
                img = cv2.imread(str(p))
                if img is None:
                    continue
                r = h.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                if r.multi_hand_landmarks:
                    return p
    return None


def run_synthetic(limit: int = 400) -> int:
    import cv2
    import mediapipe as mp

    src = find_one_hand_image()
    if src is None:
        print("[双手实验] 找不到可检测到手的图片，改用 --camera 做真人实测")
        return 1
    print(f"[双手实验] 源图: {src}")
    img = cv2.imread(str(src))
    h0, w0 = img.shape[:2]

    with mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=1,
                                  model_complexity=0) as h:
        r = h.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    lm = r.multi_hand_landmarks[0].landmark
    xs = [p.x for p in lm]
    ys = [p.y for p in lm]
    x0, x1 = int(max(0, (min(xs) - 0.06) * w0)), int(min(w0, (max(xs) + 0.06) * w0))
    y0, y1 = int(max(0, (min(ys) - 0.06) * h0)), int(min(h0, (max(ys) + 0.06) * h0))
    crop = img[y0:y1, x0:x1].copy()
    ch, cw = crop.shape[:2]
    print(f"[双手实验] 手部裁剪 {cw}x{ch}")

    def composite(overlap: float, gap_px: int = 0) -> np.ndarray:
        shift = int(cw * (1.0 - overlap)) + gap_px
        canvas = np.full((ch, cw + shift, 3), 30, np.uint8)
        canvas[0:ch, 0:cw] = crop
        canvas[0:ch, shift:shift + cw] = crop
        return canvas

    print("\n  重叠比例   检测到手数   置信度 / 手性")
    print("  " + "-" * 56)
    rows = []
    with mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=2,
                                  model_complexity=0,
                                  min_detection_confidence=0.5) as h:
        for overlap in (0.0, 0.2, 0.35, 0.5, 0.65, 0.8):
            im = composite(overlap)
            t = time.perf_counter()
            res = h.process(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            ms = (time.perf_counter() - t) * 1000
            n = len(res.multi_hand_landmarks or [])
            det = []
            for c in (res.multi_handedness or []):
                cl = c.classification[0]
                det.append(f"{cl.label}:{cl.score:.2f}")
            rows.append((overlap, n))
            print(f"  {overlap * 100:5.0f}%     {n}          {'、'.join(det) or '—'}   ({ms:.0f}ms)")

    ok = [ov for ov, n in rows if n >= 2]
    print("\n" + "=" * 58)
    if ok:
        print(f"✅ 两手重叠到 {max(ok) * 100:.0f}% 时仍能分辨出两只手")
        if max(ok) >= 0.5:
            print("   结论：双手方案可行，结印可以保持动漫原样的合掌形态。")
        else:
            print("   结论：两手一靠近就退化成一只手。双手结印需要中间隔开一点距离，")
            print("         或者改用「单手简化结印」并写进项目说明。")
    else:
        print("⚠ 连完全不重叠都只识别出 1 只手（合成图可能不自然，仅供参考）")
    print("=" * 58)
    print("注意：合成图是不自然的样本，务必再用 --camera 做真人实测。")
    return 0


# ---------------------------------------------------------------- 真人实测
def run_camera(frames: int, camera: int, width: int, height: int) -> int:
    import cv2

    from hands import HandTracker

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(camera, cv2.CAP_DSHOW if sys.platform == "win32" else 0)
    if not cap.isOpened():
        print(f"[双手实测] ✗ 打不开摄像头 {camera}")
        return 2
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    hist = Counter()
    conf = {1: [], 2: []}
    handed1 = Counter()
    handed2 = Counter()
    saved = 0
    ms_all = []
    print(f"[双手实测] 请把你**实际要用的结印姿势**摆好并保持，采集 {frames} 帧…")
    print("[双手实测] 每 30 帧会保存一张样本图，按 Q 可提前结束")

    # 用 max_hands=2：本次实测的目的就是看能否拿到两只手
    with HandTracker(max_hands=2, model_complexity=0) as tracker:
        for i in range(frames):
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            t = time.perf_counter()
            hands = tracker.process(frame)
            ms_all.append((time.perf_counter() - t) * 1000)
            n = len(hands)
            hist[n] += 1
            if n:
                conf[min(n, 2)].append(np.mean([h.score for h in hands]))
            if n == 1:
                handed1[hands[0].handedness] += 1
            if n >= 2:
                handed2[tuple(sorted(h.handedness for h in hands))] += 1

            for h in hands:
                drawing.draw_skeleton(frame, h.points, thickness=2)
            drawing.panel(frame, (0, 0, frame.shape[1], 62), alpha=0.6)
            drawing.text(frame, f"检测到 {n} 只手  ({i + 1}/{frames})", (16, 16), 24, drawing.INK)
            if n >= 2:
                drawing.text(frame, "两只手都拿到了 ✓", (16, 62), 20, drawing.OK_RGB)
            elif n == 1:
                drawing.text(frame, "只拿到 1 只手 —— 这正是问题所在", (16, 62), 20, drawing.WARN_RGB)
            else:
                drawing.text(frame, "没检测到手", (16, 62), 20, drawing.WARN_RGB)

            if i % 30 == 0:
                cv2.imwrite(str(OUT_DIR / f"frame_{i:04d}.png"), frame)
                saved += 1

            if not args_no_window:
                cv2.imshow("two_hands_probe", frame)
                if (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
                    break
    cap.release()
    cv2.destroyAllWindows()

    total = max(1, sum(hist.values()))
    print("\n" + "=" * 58)
    print(" 双手检测实测结果")
    print("=" * 58)
    for n in sorted(hist):
        label = {0: "0 只", 1: "1 只", 2: "2 只"}.get(n, f"{n} 只")
        print(f"  {label:<6} {hist[n]:>5} 帧  {100.0 * hist[n] / total:>5.1f}%")
    if conf[1]:
        print(f"  1 只手平均置信度 {np.mean(conf[1]):.3f}")
    if conf[2]:
        print(f"  2 只手平均置信度 {np.mean(conf[2]):.3f}")
    if handed1:
        print(f"  单手时的手性分布 {dict(handed1)}")
    if handed2:
        print(f"  双手时的手性组合 {dict(handed2)}（若左右摇摆说明顺序不稳，需要固定排序）")
    print(f"  单帧耗时 平均 {np.mean(ms_all):.1f} ms / P95 {np.percentile(ms_all, 95):.1f} ms")
    print(f"  样本图 {saved} 张 -> {OUT_DIR}")

    two_rate = 100.0 * hist[2] / total
    print("-" * 58)
    if two_rate >= 80:
        print(f"✅ 双手检测率 {two_rate:.0f}% —— 可做双手结印（动漫原样）")
    elif two_rate >= 40:
        print(f"⚠ 双手检测率 {two_rate:.0f}% —— 时好时坏，两手要稍微分开一些")
    else:
        print(f"❌ 双手检测率 {two_rate:.0f}% —— 这个姿势基本只能拿到一只手")
        print("   建议：① 两手之间留出可见缝隙；② 调亮光线、靠近摄像头；")
        print("         ③ 若始终不行，改用「单手简化结印」并在说明里讲清楚这个取舍")
    print("=" * 58)
    return 0


args_no_window = False


def main(argv=None) -> int:
    global args_no_window
    console.setup()
    ap = argparse.ArgumentParser(description="双手检测诊断")
    ap.add_argument("--synthetic", action="store_true", help="合成重叠实验")
    ap.add_argument("--camera", type=int, default=0, help="真人实测帧数（0=不做）")
    ap.add_argument("--camera-index", type=int, default=0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--no-window", action="store_true", help="不开窗口（自动化用）")
    args = ap.parse_args(argv)
    args_no_window = args.no_window

    did = False
    if args.synthetic or not args.camera:
        did = True
        rc = run_synthetic()
        if args.camera:
            print()
    if args.camera:
        did = True
        rc = run_camera(args.camera, args.camera_index, args.width, args.height)
    if not did:
        ap.print_help()
        return 1
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
