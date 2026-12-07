"""实时推理 / 预览工具（桌面引擎）。

两种用途：
  1) 第二次课之前的「21 点彩虹骨骼」演示 —— 只要有摄像头就能跑；
  2) 训练出模型后，接上分类器做实时识别演示。

没有模型时不会报错，只做关键点预览（分类器是可选的）。
模型是 TFLite，加载用 tensorflow（训练阶段再装），未装时自动跳过分类。

用法：
    python src/infer.py                           # 实时预览
    python src/infer.py --frames 120 --no-window  # 无窗口自检（跑 120 帧后退出并打印统计）
    python src/infer.py --source demo.mp4 --record out.mp4
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import drawing  # noqa: E402
import features  # noqa: E402
import seals  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS = PROJECT_ROOT / "models"


# ---------------------------------------------------------------- 分类器
class Classifier:
    """分类器封装：优先 TFLite，其次纯 numpy 的 .npz（TF 被系统拦截时）。

    加载失败不致命，只是没有分类结果。两条路线的输入都是 63/128 维特征，
    标准化参数都必须与训练同源（DESIGN.md §3.3）。
    """

    def __init__(self, model_path: Path, labels_path: Path,
                 norm_path: Path | None = None,
                 mlp_path: Path | None = None) -> None:
        self.ok = False
        self.labels: list[str] = []
        self._interp = None
        self._mlp = None
        self.kind = ""                 # "tflite" / "numpy"
        self.reason = ""
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None

        if not labels_path.exists():
            self.reason = f"缺少 {labels_path.name}（先跑 src/train.py）"
            return
        self.labels = json.loads(labels_path.read_text(encoding="utf-8"))["classes"]

        tflite_err = ""
        # ---------- 路线 1：TFLite ----------
        if model_path.suffix == ".npz":
            tflite_err = "指定的是 .npz 权重"
        elif model_path.exists():
            try:
                import tensorflow as tf  # noqa: F401

                from tensorflow.lite.python.interpreter import Interpreter  # type: ignore

                interp = Interpreter(model_path=str(model_path), num_threads=1)
                interp.allocate_tensors()
                self._interp = interp
                self._in = interp.get_input_details()[0]
                self._out = interp.get_output_details()[0]
                self.in_dim = int(np.prod(self._in["shape"][1:]))   # 63 或 128

                if norm_path is not None and norm_path.exists():
                    stats = json.loads(norm_path.read_text(encoding="utf-8"))
                    if int(stats.get("feature_dim", -1)) != self.in_dim:
                        self.reason = (f"norm_stats 维度 {stats.get('feature_dim')} "
                                       f"与模型输入 {self.in_dim} 不一致，拒绝加载")
                        return
                    self.mean = np.asarray(stats["mean"], dtype=np.float32)
                    self.std = np.asarray(stats["std"], dtype=np.float32)
                self.kind = "tflite"
                self.ok = True
                return
            except ImportError:
                tflite_err = "TensorFlow 未安装或不可用"
            except Exception as exc:  # 常见于 Smart App Control 拦截 DLL
                tflite_err = f"TFLite 加载失败: {type(exc).__name__}: {str(exc)[:120]}"
        else:
            tflite_err = f"没有 {model_path.name}"

        # ---------- 路线 2：.npz + numpy 前向 ----------
        npz = mlp_path or (model_path.with_suffix(".npz"))
        if npz.exists():
            try:
                from mlp_numpy import NumpyMLP

                self._mlp = NumpyMLP(npz)
                self.in_dim = self._mlp.in_dim
                if len(self.labels) != self._mlp.out_dim:
                    self.reason = (f"类别数不一致：labels.json {len(self.labels)} 类，"
                                   f"模型输出 {self._mlp.out_dim} 类")
                    return
                self.kind = "numpy"
                self.ok = True
                return
            except Exception as exc:  # pragma: no cover
                self.reason = f"npz 加载失败: {type(exc).__name__}: {exc}"
                return

        self.reason = f"{tflite_err}；也没有 {npz.name}"

    def predict(self, vec: np.ndarray) -> tuple[str, float, list[tuple[str, float]]]:
        x = np.asarray(vec, dtype=np.float32)
        if self.kind == "tflite":
            x = x.reshape(1, -1)
            if self.mean is not None and self.std is not None:
                x = (x - self.mean) / self.std
            self._interp.set_tensor(self._in["index"], x)
            self._interp.invoke()
            probs = np.asarray(self._interp.get_tensor(self._out["index"])).reshape(-1)
        else:
            probs = self._mlp.predict_proba(x)[0]
        order = np.argsort(probs)[::-1][:3]
        top = [(self.labels[i], float(probs[i])) for i in order]
        return top[0][0], top[0][1], top


# ---------------------------------------------------------------- 主流程
def build_source(args):
    import cv2

    if args.source:
        cap = cv2.VideoCapture(args.source)
        kind = f"视频文件 {Path(args.source).name}"
    else:
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else 0
        cap = cv2.VideoCapture(args.camera, backend)
        kind = f"摄像头 {args.camera}"
    if not cap.isOpened():
        return None, f"{kind} 打开失败"
    if not args.source:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    return cap, kind


def run(args) -> int:
    import cv2

    from hands import HandTracker

    cap, kind = build_source(args)
    if cap is None:
        print(f"[infer] ✗ {kind}")
        print("[infer]   摄像头被占用时先关掉会议软件；或先跑 python src/selftest.py 看设备列表")
        return 2

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or args.width
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or args.height
    writer = None
    if args.record:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(args.record), fourcc, 25.0, (w, h))

    clf = Classifier(MODELS / args.model, MODELS / "labels.json",
                     MODELS / "norm_stats.json")
    backend = {"tflite": "TFLite", "numpy": "numpy"}.get(clf.kind, "—")
    print(f"[infer] 输入: {kind}  {w}x{h}  模型: "
          f"{'已加载 ' + str(len(clf.labels)) + ' 类（' + args.model + ' / ' + backend + '）' if clf.ok else '未启用（' + clf.reason + '）'}")

    tracker = HandTracker(max_hands=args.max_hands, model_complexity=args.complexity)
    latencies = deque(maxlen=60)
    detect = 0
    frames = 0
    t_start = time.time()
    prob_hist = deque(maxlen=5)     # 简易时序平滑（完整状态机见 DESIGN.md §4.2）
    last_label, last_prob = "", 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames += 1
            if not args.source and not args.no_mirror:
                frame = cv2.flip(frame, 1)
            display = frame.copy()

            t0 = time.perf_counter()
            hands = tracker.process(frame)
            latencies.append((time.perf_counter() - t0) * 1000.0)

            if hands:
                detect += 1
                primary = hands[0]
                second = hands[1] if len(hands) > 1 else None
                for h in hands:
                    drawing.draw_skeleton(display, h.points, thickness=2)
                    drawing.draw_hand_box(display, h.points, drawing.OK_RGB,
                                          label=h.handedness, ascii_fallback=h.handedness)

                if clf.ok:
                    # 模型输入维度决定用「单手 63 维」还是「双手 128 维」
                    vec = (features.normalize_pair(primary.points,
                                                   second.points if second else None)
                           if clf.in_dim == features.PAIR_DIM else primary.vector)
                    label, prob, top3 = clf.predict(vec)
                    prob_hist.append(top3)
                    # 5 帧多数投票：单帧分类必然抖，投票是最省事的第一层平滑
                    votes: dict[str, float] = {}
                    for t3 in prob_hist:
                        votes[t3[0][0]] = votes.get(t3[0][0], 0.0) + t3[0][1]
                    best = max(votes, key=votes.get)
                    last_label, last_prob = best, votes[best] / len(prob_hist)
                    _draw_probs(display, top3, seals.cn(best), last_prob)
            else:
                prob_hist.clear()

            _draw_status(display, args, len(hands), last_label, last_prob, latencies)
            if writer is not None:
                writer.write(display)
            if not args.no_window:
                cv2.imshow("infer", display)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
            if args.frames and frames >= args.frames:
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        tracker.close()
        cv2.destroyAllWindows()

    elapsed = max(1e-6, time.time() - t_start)
    avg = float(np.mean(latencies)) if latencies else 0.0
    p95 = float(np.percentile(latencies, 95)) if latencies else 0.0
    print("\n[infer] ===== 统计 =====")
    print(f"[infer] 帧数          {frames}")
    print(f"[infer] 检测到手的帧  {detect}  ({100.0 * detect / max(1, frames):.1f}%)")
    print(f"[infer] 端到端吞吐    {frames / elapsed:.1f} FPS")
    print(f"[infer] MediaPipe 单帧  平均 {avg:.1f} ms / P95 {p95:.1f} ms")
    if args.record:
        print(f"[infer] 录制          {args.record}")
    return 0 if frames else 1


def _draw_status(display, args, hand_count: int, label, prob, latencies) -> None:
    import cv2

    h, w = display.shape[:2]
    drawing.panel(display, (0, 0, w, 56), alpha=0.55)
    avg = float(np.mean(latencies)) if latencies else 0.0
    fps = 1000.0 / avg if avg > 0 else 0.0
    drawing.text(display, "结印识别", (20, 16), 24, drawing.INK)
    if hand_count:
        drawing.text(display, f"{hand_count} 只手", (150, 18), 18,
                     drawing.OK_RGB if hand_count >= 2 else drawing.DIM)
    drawing.text(display, f"{avg:.1f} ms · {fps:.0f} FPS", (w - 20, 18), 18, drawing.MUTE, anchor="rt")
    if not hand_count:
        drawing.text(display, "把手放进画面", (w // 2, h - 60), 30, drawing.WARN_RGB, anchor="ct")


def _draw_probs(display, top3, label_cn, prob) -> None:
    import cv2

    h, w = display.shape[:2]
    panel_h = 132
    drawing.panel(display, (w - 260, h - panel_h - 16, w - 16, h - 16), alpha=0.72)
    drawing.text(display, label_cn, (w - 240, h - panel_h), 56, drawing.INK)
    drawing.text(display, f"{prob * 100:.0f}%", (w - 36, h - panel_h + 8), 22, drawing.GOLD_RGB, anchor="rt")
    for i, (lab, p) in enumerate(top3):
        y = h - panel_h + 62 + i * 24
        color = drawing.GOLD_RGB if i == 0 else drawing.DIM
        drawing.text(display, seals.cn(lab), (w - 240, y), 18, color)
        cv2.rectangle(display, (w - 196, y + 2), (w - 60, y + 12), (44, 54, 66), -1)
        cv2.rectangle(display, (w - 196, y + 2), (w - 196 + int(136 * p), y + 12),
                      features.bgr(color), -1)
        drawing.text(display, f"{p * 100:.0f}%", (w - 36, y - 2), 15, drawing.MUTE, anchor="rt")


def main(argv=None) -> int:
    import console

    console.setup()
    ap = argparse.ArgumentParser(description="结印实时预览 / 推理")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--source", default="", help="改用视频文件（离线回放测试）")
    ap.add_argument("--model", default="seal_mlp.tflite",
                    help="模型文件名（默认 seal_mlp.tflite；TF 不可用时自动改读同名 .npz，"
                         "也可直接指定 seal_mlp_torch.npz 或 seal_mlp.npz）")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--complexity", type=int, default=0, choices=[0, 1])
    ap.add_argument("--max-hands", type=int, default=2, choices=[1, 2],
                    help="最多检测几只手。结印多为双手合印，默认 2")
    ap.add_argument("--frames", type=int, default=0, help="跑 N 帧后退出（0=一直跑）")
    ap.add_argument("--no-window", action="store_true", help="不开窗口（无显示器/自动化测试）")
    ap.add_argument("--no-mirror", action="store_true")
    ap.add_argument("--record", default="", help="录制带标注的视频到该路径")
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
