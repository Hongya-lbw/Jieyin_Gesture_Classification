"""用磁盘上的图片验证「真实检测链路」。

用途：摄像头前没人时，也能证明「图像 → 21 点关键点 → 63 维特征 → 落盘」确实通了。
它会扫描指定目录下的图片，逐张跑 MediaPipe，统计有多少张检测到手，
并把检测结果最完整的那张画上彩虹骨骼保存下来。

用法：
    python src/verify_images.py --dirs D:\\photos --limit 200
    python src/verify_images.py --dirs . --limit 50 --out data/_selftest
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import console  # noqa: E402
import drawing  # noqa: E402
import features  # noqa: E402
import seals  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def iter_images(dirs: list[Path], limit: int):
    n = 0
    for d in dirs:
        if not d.exists():
            continue
        for p in d.rglob("*"):
            if p.suffix.lower() in EXTS and p.is_file():
                yield p
                n += 1
                if limit and n >= limit:
                    return


def main(argv=None) -> int:
    console.setup()
    ap = argparse.ArgumentParser(description="用图片验证真实检测链路")
    ap.add_argument("--dirs", nargs="+", default=[str(PROJECT_ROOT)])
    ap.add_argument("--limit", type=int, default=300, help="最多扫描多少张图片")
    ap.add_argument("--out", default=str(PROJECT_ROOT / "data" / "_selftest"))
    ap.add_argument("--save-csv", action="store_true", help="把检测到的特征写进 CSV（验证数据格式）")
    args = ap.parse_args(argv)

    import cv2

    from hands import HandTracker

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    dirs = [Path(d).resolve() for d in args.dirs]

    scanned = detected = 0
    best = None           # (hand_size, path, frame, hand)
    rows: list[dict] = []
    t_lat: list[float] = []

    import time

    with HandTracker() as tracker:
        for path in iter_images(dirs, args.limit):
            img = cv2.imread(str(path))
            if img is None:
                continue
            scanned += 1
            t0 = time.perf_counter()
            hands = tracker.process(img)
            t_lat.append((time.perf_counter() - t0) * 1000)
            if not hands:
                continue
            detected += 1
            hand = hands[0]
            size = hand.hand_size()
            if best is None or size > best[0]:
                best = (size, path, img.copy(), hand)
            if args.save_csv:
                vec = hand.vector
                row = {"label": "unlabeled", "handedness": hand.handedness,
                       "det_score": round(hand.score, 5), "source": path.name}
                for i in range(features.N_POINTS):
                    for j, axis in enumerate("xyz"):
                        row[f"{axis}{i}"] = round(float(vec[i * 3 + j]), 6)
                rows.append(row)

    print(f"[verify] 扫描 {scanned} 张图片，检测到手 {detected} 张"
          f"（{100.0 * detected / max(1, scanned):.1f}%）")
    if t_lat:
        print(f"[verify] 单帧平均 {np.mean(t_lat):.1f} ms / P95 {np.percentile(t_lat, 95):.1f} ms")

    if best is None:
        print("[verify] ⚠ 这些图片里没有检测到手。")
        print("[verify]   换一个含手的目录：请摄像头的照片目录，或先录一段视频再用 --source 跑 infer.py")
        return 1

    size, path, frame, hand = best
    drawing.draw_skeleton(frame, hand.points, thickness=2)
    drawing.panel(frame, (0, 0, frame.shape[1], 64), alpha=0.6)
    drawing.text(frame, f"检测到手 {hand.handedness}  score={hand.score:.2f}", (16, 18), 22, drawing.INK)
    drawing.text(frame, f"手框短边占比 {size:.2f} · 来源 {path.name}", (16, 76), 18, drawing.DIM)
    shot = out_dir / "detected_hand.png"
    cv2.imwrite(str(shot), frame)

    vec = hand.vector
    print(f"[verify] ✅ 真实检测成功：{path.name}")
    print(f"[verify]    手性={hand.handedness} score={hand.score:.3f} 手框短边={size:.3f}")
    print(f"[verify]    图像 {frame.shape[1]}x{frame.shape[0]} -> 21 点 -> 63 维特征 "
          f"(前 6 维 {np.round(vec[:6], 3).tolist()})")
    print(f"[verify]    手指伸展度 { {k: round(v, 2) for k, v in hand.ratios().items()} }")
    print(f"[verify]    已保存标注图: {shot}")

    if args.save_csv and rows:
        csv_path = out_dir / "detected_features.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"[verify]    已写出 {len(rows)} 行特征 → {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
