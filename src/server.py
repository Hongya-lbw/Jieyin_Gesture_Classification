"""网页版数据采集服务（本地）。

架构（有意为之）：
    浏览器 = 控制面板 + HUD（DOM 绘制，字体清晰，能做动画）
    Python = 摄像头 / MediaPipe / 门控 / 落盘

为什么不让浏览器自己跑 MediaPipe：
  1) 特征归一化只能有一份实现（DESIGN.md §5.9 的「单一真源」），
     浏览器端跑就必须再写一份 normalize.ts，多一处不一致的风险；
  2) CSV 要直接写进 data/raw/session_xxx/，浏览器只能下载到「下载」文件夹，
     多一步搬文件，孩子和家长容易搬错；
  3) 摄像头走 Python 的 DirectShow 更稳，不受浏览器授权/HTTPS 策略影响；
  4) 不用下载 20 MB 的 wasm 与模型，离线可用。

启动：
    python src/server.py            # 然后浏览器打开 http://127.0.0.1:8765
    python src/server.py --port 9000 --no-browser
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import threading
import time
import webbrowser
from collections import Counter, deque
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import cv2

import dataset
import drawing
import features
import seals
from collect import (PLANS, STATE_CN, Gate, GateConfig, SessionWriter, build_plan,
                     eta_seconds)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = PROJECT_ROOT / "web"
STUDIO_FILE = WEB_DIR / "studio.html"       # 新版：采集 + 推理一页
COLLECTOR_FILE = WEB_DIR / "collector.html" # 旧版采集台（保留兼容）
RECOGNIZE_FILE = WEB_DIR / "recognize.html" # 旧版识别页（保留兼容）
MODELS = PROJECT_ROOT / "models"
LOG_DIR = PROJECT_ROOT / "data" / "_logs"

# 摄像头“全灰/占位图”判定：灰度标准差低 + 某一灰度值占比高。
# 典型场景：笔记本隐私挡板关闭、Windows 相机权限关闭、虚拟摄像头没有输入源。
BLANK_STD = 15.0
BLANK_FRAMES = 20


log = logging.getLogger("collector")


def setup_logging() -> Path:
    """把服务日志落盘 —— 出问题时能有证据，而不是靠猜。"""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    path = LOG_DIR / f"server_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s"))
    stream = logging.StreamHandler()
    stream.setFormatter(logging.Formatter("[server] %(levelname)s %(message)s"))
    log.handlers[:] = [handler, stream]
    log.setLevel(logging.INFO)
    return path



# ================================================================ 采集线程
class CaptureWorker(threading.Thread):
    """一个线程负责全部摄像头与推理工作（MediaPipe 只在这一线程里跑）。"""

    def __init__(self, camera: int, width: int, height: int, complexity: int,
                 cfg: GateConfig, max_hands: int = 2,
                 model_name: str = "seal_mlp.tflite",
                 camera_backend: str = "auto") -> None:
        super().__init__(daemon=True)
        self.camera_index = camera
        self.req_w, self.req_h = width, height
        self.complexity = complexity
        self.max_hands = max_hands
        self.model_name = model_name
        self.camera_backend = camera_backend

        # ---- 摄像头状态（支持自动挑选与运行时切换）----
        self._camera_index_used = camera
        self._camera_backend_name = ""
        self._camera_blank = False       # 连续多帧接近纯色/占位图
        self._blank_run = 0
        self._blank_logged = False
        self._camera_switch = False      # 页面点「换个摄像头」时置 True
        self._cam_cursor = 0
        self._read_fail_run = 0
        self._cam_fail_logged = False

        self._lock = threading.RLock()
        self._frame_ready = threading.Condition(self._lock)
        self._jpeg: bytes = b""
        self._jpeg_seq = 0
        self._running = True

        self._gate = Gate(cfg)
        self._writer: SessionWriter | None = None
        self._paused = False
        self._decision_state = "idle"
        self._decision_reason = ""
        self._warnings: list[str] = []
        self._hints: list[str] = []
        self._flicker = 0.0
        self._effective_count = 0
        self._stable_run = 0
        self._hand_present = False
        self._hand_count = 0
        self._handedness = ""
        self._hand_score = 0.0
        self._width = self._height = 0
        self._camera_open = False
        self._error = ""
        self._fps = 0.0
        self._ms = 0.0
        self._ts = deque(maxlen=30)

        self._plan_name = ""
        self._steps: list[dict] = []
        self._step_idx = 0
        self._single_target = 120
        self._session_done = False

        # ---- 实时识别（与采集共用同一帧，互不影响）----
        self._clf = None                   # infer.Classifier，模型缺失时为 None
        self._recog_error = ""             # 模型加载/推理失败原因（给页面显示）
        self._recog_hist: deque = deque(maxlen=5)   # 最近 5 帧多帧投票
        self._recog_label = ""
        self._recog_conf = 0.0
        self._recog_stable = 0
        self._recog_top3: list[dict] = []

        self._progress_cache: dict = {}
        self._progress_t = 0.0
        self._boot_time = time.time()      # 注意：不能叫 _started，那是 Thread 的内部属性

    # ------------------------------------------------------------ 摄像头挑选
    def _camera_combos(self) -> list[tuple[int, int, str]]:
        """候选 (设备序号, OpenCV 后端, 后端名)。

        每个序号都会试 DSHOW 和 MSMF 两种后端 —— Windows 上两种后端对
        不同驱动表现不同，值得都试一遍。找到有画面的一台就立即停止。
        """
        if self.camera_backend == "dshow":
            backends = [(cv2.CAP_DSHOW, "dshow")]
        elif self.camera_backend == "msmf":
            backends = [(cv2.CAP_MSMF, "msmf")]
        else:
            backends = [(cv2.CAP_DSHOW, "dshow"), (cv2.CAP_MSMF, "msmf")]

        indexes = [self.camera_index] + [i for i in range(4) if i != self.camera_index]
        combos: list[tuple[int, int, str]] = []
        for idx in indexes:
            for backend, name in backends:
                combos.append((idx, backend, name))
        return combos

    @staticmethod
    def _blank_stats(frame) -> tuple[float, float]:
        """返回 (灰度标准差, 出现最多的灰度占比)。占位图 = 低标准差 + 高占比。"""
        small = cv2.resize(frame, (160, 120))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        std = float(gray.std())
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
        dominant = float(hist.max()) / float(gray.size)
        return std, dominant

    @staticmethod
    def _is_blank_stats(std: float, dominant: float) -> bool:
        """灰色占位图的两个特征：整体很平，或者某一种颜色占满画面。

        用“且/或”组合而不是单看方差：占位图中间常常有个锁形图标，
        图标足够大时方差会被抬上去，但灰色背景的占比仍然很高。
        """
        return (std < BLANK_STD and dominant > 0.45) or dominant > 0.72

    @classmethod
    def _looks_blank(cls, frame) -> bool:
        std, dominant = cls._blank_stats(frame)
        return cls._is_blank_stats(std, dominant)

    def _probe_camera(self, idx: int, backend: int) -> tuple[float, bool]:
        """试开并试读，返回 (灰度标准差, 是否疑似占位图)；无论如何都会释放设备。

        为什么要释放：Windows 上同一台摄像头被两个 VideoCapture 同时打开时，
        第二个常常直接失败。先探测、再重开选中的那个，最稳。
        """
        cap = cv2.VideoCapture(idx, backend)
        if not cap.isOpened():
            cap.release()
            return -1.0, True
        try:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.req_w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.req_h)
            frame = None
            for _ in range(10):          # 有些摄像头前几帧是黑的，多读几帧
                ok, f = cap.read()
                if ok and f is not None:
                    frame = f
                time.sleep(0.02)
            if frame is None:
                return -1.0, True
            std, _ = self._blank_stats(frame)
            return std, self._looks_blank(frame)
        finally:
            cap.release()

    def _open_plain(self, idx: int, backend: int):
        cap = cv2.VideoCapture(idx, backend)
        if not cap.isOpened():
            cap.release()
            return None
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.req_w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.req_h)
        return cap

    def _open_camera(self, next_combo: bool = False):
        """按候选项找摄像头：优先有真实画面的；全都像占位图则取方差最大的。

        next_combo=True 用于「换个摄像头」：从当前候选的下一个开始找。
        """
        combos = self._camera_combos()
        if not combos:
            return None
        start = (self._cam_cursor + 1) % len(combos) if next_combo else 0
        order = combos[start:] + combos[:start]

        best = None        # (std, abs_pos, idx, backend, name, blank)
        chosen = None
        for pos, (idx, backend, name) in enumerate(order):
            abs_pos = (start + pos) % len(combos)
            std, blank = self._probe_camera(idx, backend)
            if std < 0:
                log.debug("摄像头探测 %d/%s：打开失败", idx, name)
                continue
            log.info("摄像头探测 %d/%s：std=%.1f %s", idx, name, std,
                     "（疑似灰色占位）" if blank else "（有画面）")
            cand = (std, abs_pos, idx, backend, name, blank)
            if not blank:
                # 只要不是占位图，就选它（哪怕方差比某个占位图低）
                chosen = cand
                break
            if best is None or std > best[0]:
                best = cand

        if chosen is None:
            chosen = best
        if chosen is None:
            with self._lock:
                self._camera_open = False
                self._error = ("找不到可用的摄像头：可能被其他程序占用、"
                               "Windows 相机权限关闭，或设备被禁用")
            if not self._cam_fail_logged:
                self._cam_fail_logged = True
                log.error("没有可用的摄像头（将每 2 秒自动重试）")
            return None

        _, abs_pos, idx, backend, name, blank = chosen
        cap = self._open_plain(idx, backend)
        if cap is None:
            with self._lock:
                self._camera_open = False
                self._error = f"摄像头 {idx}/{name} 再次打开失败（可能被占用）"
            if not self._cam_fail_logged:
                self._cam_fail_logged = True
                log.error("摄像头 %d/%s 重开失败（可能被占用）", idx, name)
            return None

        self._cam_fail_logged = False
        self._cam_cursor = abs_pos
        self._camera_index_used = idx
        self._camera_backend_name = name
        self._blank_run = 0
        self._blank_logged = False
        self._read_fail_run = 0
        with self._lock:
            self._camera_open = True
            self._camera_blank = bool(blank)
            self._error = ""
            self._width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or self.req_w
            self._height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or self.req_h
            # 换摄像头后，旧的投票结果就作废
            self._recog_hist.clear()
            self._recog_label = ""
            self._recog_conf = 0.0
            self._recog_stable = 0
            self._recog_top3 = []
        log.info("使用摄像头 %d/%s %dx%d%s", idx, name,
                 self._width, self._height,
                 "（画面疑似灰色占位）" if blank else "")
        return cap

    def _update_camera_blank(self, frame) -> None:
        """连续多帧接近纯色 -> 标记 camera.blank，供页面提示。"""
        std, dominant = self._blank_stats(frame)
        suspicious = self._is_blank_stats(std, dominant)
        self._blank_run = self._blank_run + 1 if suspicious else 0
        blank = self._blank_run >= BLANK_FRAMES
        with self._lock:
            self._camera_blank = blank
        if blank and not self._blank_logged:
            self._blank_logged = True
            log.warning("摄像头画面接近全灰/占位图：检查隐私挡板、Windows 相机权限、"
                        "或点页面上的「换个摄像头」")
        elif not blank:
            self._blank_logged = False

    # ------------------------------------------------------------ 线程主体
    def run(self) -> None:
        from hands import HandTracker          # 延迟导入：避免主进程启动就加载 TFLite

        # 识别模型先加载：即使摄像头暂时打不开，页面也能显示模型状态
        from infer import Classifier

        clf = Classifier(MODELS / self.model_name, MODELS / "labels.json",
                         MODELS / "norm_stats.json")
        if clf.ok:
            self._clf = clf
            log.info("识别模型已加载: %s (%s, %d 维, %d 类)",
                     self.model_name, clf.kind, clf.in_dim, len(clf.labels))
        else:
            self._recog_error = clf.reason
            log.warning("识别未启用: %s", clf.reason)

        # 自动挑摄像头：隐私挡板/权限/虚拟摄像头经常只给一张灰色占位图
        cap = self._open_camera()
        try:
            tracker = HandTracker(max_hands=self.max_hands, model_complexity=self.complexity)
        except Exception as exc:
            # 最常见原因：启动脚本选错了 Python（例如 3.13 + 新版 mediapipe 没有 solutions.hands）
            with self._lock:
                self._camera_open = False
                self._error = f"MediaPipe 初始化失败：{exc}"
            if cap is not None:
                cap.release()
            log.error("MediaPipe 初始化失败：%s", exc)
            return

        try:
            while self._running:
                # 没有可用的摄像头：每隔一会儿重试（用户可能刚打开隐私挡板/插上摄像头）
                if cap is None:
                    self._camera_switch = False
                    time.sleep(2.0)
                    cap = self._open_camera(next_combo=True)
                    continue

                # 页面点了「换个摄像头」
                if self._camera_switch:
                    self._camera_switch = False
                    log.info("正在切换摄像头…")
                    cap.release()
                    with self._lock:
                        self._camera_open = False
                        self._camera_blank = False
                        self._jpeg = b""
                        self._jpeg_seq += 1
                    with self._frame_ready:
                        self._frame_ready.notify_all()
                    # 立即重新探测，不走进“无摄像头”的 2 秒等待
                    cap = self._open_camera(next_combo=True)
                    continue

                ok, frame = cap.read()
                if not ok:
                    self._read_fail_run += 1
                    with self._lock:
                        self._error = "读帧失败"
                    if self._read_fail_run >= 30:
                        # 摄像头被拔掉/驱动崩溃：释放后重新探测
                        log.warning("连续读帧失败，重新探测摄像头")
                        cap.release()
                        cap = None
                        self._read_fail_run = 0
                        with self._lock:
                            self._camera_open = False
                    time.sleep(0.05)
                    continue

                self._read_fail_run = 0
                self._update_camera_blank(frame)
                frame = cv2.flip(frame, 1)      # 镜像：符合 MediaPipe 的 selfie 手性假设
                t0 = time.perf_counter()
                hands = tracker.process(frame)
                ms = (time.perf_counter() - t0) * 1000.0

                self._tick(hands, ms)

                display = frame
                ok_color = drawing.OK_RGB if self._decision_state == "saving" else drawing.WARN_RGB
                for h in hands:
                    drawing.draw_skeleton(display, h.points, thickness=2)
                    drawing.draw_hand_box(display, h.points, ok_color)

                ok_jpg, buf = cv2.imencode(".jpg", display, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                if ok_jpg:
                    with self._frame_ready:
                        self._jpeg = buf.tobytes()
                        self._jpeg_seq += 1
                        self._frame_ready.notify_all()
        finally:
            tracker.close()
            if cap is not None:
                cap.release()
            with self._lock:
                self._camera_open = False

    def _tick(self, hands: list, ms: float) -> None:
        """一帧的全部决策：门控 → 落盘 → 计划推进。"""
        now = time.time()
        primary = hands[0] if hands else None
        second = hands[1] if len(hands) > 1 else None
        with self._lock:
            self._ms = ms
            self._ts.append(now)
            if len(self._ts) >= 5:
                span = self._ts[-1] - self._ts[0]
                self._fps = (len(self._ts) - 1) / span if span > 0 else 0.0
            self._hand_present = primary is not None
            self._hand_count = len(hands)
            if primary is not None:
                self._handedness = primary.handedness
                self._hand_score = float(primary.score)

            self._update_recognition(primary, second)

            d = self._gate.update(hands, now, self._paused)
            self._decision_state = d.state
            self._decision_reason = d.reason
            self._warnings = list(d.warnings)
            self._hints = list(d.hints)
            self._flicker = d.flicker
            self._effective_count = d.effective_count
            self._stable_run = d.stable_run

            if d.save and primary is not None and self._writer is not None:
                self._writer.add(primary.points, primary.handedness, primary.score, second)

            # 计划/单会话推进
            w = self._writer
            if w is not None and w.count >= self._target_of_current():
                self._finish_current()
        self._refresh_progress(now)

    def _update_recognition(self, primary, second) -> None:
        """每帧跑一次分类 + 5 帧多数投票。

        和采集共用同一帧数据：采集负责“存不存”，识别只负责“现在像什么”。
        没有手时清空投票历史，避免手离开画面后还残留旧答案。
        """
        if self._clf is None:
            return
        if primary is None:
            self._recog_hist.clear()
            self._recog_label = ""
            self._recog_conf = 0.0
            self._recog_stable = 0
            self._recog_top3 = []
            return

        try:
            if self._clf.in_dim == features.PAIR_DIM:
                vec = features.normalize_pair(
                    primary.points, second.points if second is not None else None)
            else:
                vec = primary.vector
            label, conf, top3 = self._clf.predict(vec)
        except Exception as exc:      # 推理失败不该拖垮采集线程
            self._recog_hist.clear()
            msg = f"识别失败: {type(exc).__name__}: {exc}"
            if msg != self._recog_error:
                log.warning(msg)
            self._recog_error = msg
            return

        self._recog_error = ""
        self._recog_hist.append((label, float(conf)))
        votes = Counter(l for l, _ in self._recog_hist)
        best = max(votes, key=lambda lab: (votes[lab], lab == label))
        confs = [c for lab, c in self._recog_hist if lab == best]
        self._recog_label = best
        self._recog_conf = float(sum(confs) / len(confs))
        self._recog_stable = int(votes[best])
        self._recog_top3 = [
            {"label": lab, "label_cn": seals.cn(lab), "p": round(float(p), 4)}
            for lab, p in top3
        ]

    def _target_of_current(self) -> int:
        if self._steps and self._step_idx < len(self._steps):
            return self._steps[self._step_idx]["target"]
        return self._single_target

    def _finish_current(self) -> None:
        """当前会话达标：收尾，并按需自动进入下一步。"""
        w = self._writer
        if w is None:
            return
        label = w.label
        count = w.count
        w.close({"resolution": [self._width, self._height], "via": "web"})
        self._session_done = True
        if self._steps and self._step_idx < len(self._steps):
            self._steps[self._step_idx]["count"] = count
            self._steps[self._step_idx]["done"] = True
            self._step_idx += 1
            if self._step_idx < len(self._steps):
                nxt = self._steps[self._step_idx]
                self._open_session(nxt["label"], nxt["bg_tag"], nxt["dist_tag"])
                return
            self._plan_name = ""              # 计划完成
        self._writer = None
        self._gate.reset()

    def _open_session(self, label: str, bg_tag: str, dist_tag: str) -> None:
        self._writer = SessionWriter(label=label, bg_tag=bg_tag, dist_tag=dist_tag)
        self._gate.reset()
        self._session_done = False

    # ------------------------------------------------------------ 对外操作
    def start_session(self, label: str, bg_tag: str, dist_tag: str,
                      target: int | None = None) -> dict:
        with self._lock:
            if self._writer is not None:
                self._writer.close({"resolution": [self._width, self._height], "superseded": True})
            self._plan_name = ""
            self._steps = []
            self._step_idx = 0
            self._single_target = int(target or 120)
            self._open_session(label, bg_tag, dist_tag)
            log.info("开始采集 %s [%s/%s] target=%d -> %s", label, bg_tag, dist_tag,
                     self._single_target, self._writer.session_id if self._writer else "?")
            return {"ok": True, "session_id": self._writer.session_id,
                    "target": self._single_target}

    def start_plan(self, name: str, target: int | None = None) -> dict:
        if name not in PLANS:
            return {"ok": False, "error": f"未知计划 {name}"}
        with self._lock:
            if self._writer is not None:
                self._writer.close({"resolution": [self._width, self._height], "superseded": True})
            self._steps = build_plan(name, target)
            self._plan_name = name
            self._step_idx = 0
            s = self._steps[0]
            self._open_session(s["label"], s["bg_tag"], s["dist_tag"])
            return {"ok": True, "steps": len(self._steps)}

    def stop(self) -> dict:
        with self._lock:
            if self._writer is not None:
                log.info("结束采集 %s，共 %d 帧", self._writer.label, self._writer.count)
                self._writer.close({"resolution": [self._width, self._height], "via": "web-stop"})
                self._writer = None
            self._plan_name = ""
            self._steps = []
            self._step_idx = 0
            self._gate.reset()
            self._session_done = False
            return {"ok": True}

    def switch_label(self, label: str) -> dict:
        with self._lock:
            w = self._writer
            bg = w.bg_tag if w else "desk_day"
            dist = w.dist_tag if w else "mid"
            if w is not None:
                w.close({"resolution": [self._width, self._height], "switched": True})
            self._plan_name = ""
            self._steps = []
            self._step_idx = 0
            self._open_session(label, bg, dist)
            return {"ok": True, "session_id": self._writer.session_id}

    def set_paused(self, paused: bool) -> dict:
        with self._lock:
            self._paused = bool(paused)
            return {"ok": True, "paused": self._paused}

    def switch_camera(self) -> dict:
        """请求采集线程换下一个候选摄像头（页面「换个摄像头」）。"""
        with self._lock:
            self._camera_switch = True
        log.info("收到切换摄像头请求")
        return {"ok": True, "message": "正在切换摄像头…"}

    def shutdown(self) -> None:
        with self._lock:
            self._running = False
            if self._writer is not None:
                self._writer.close({"resolution": [self._width, self._height], "shutdown": True})
                self._writer = None
        with self._frame_ready:
            self._frame_ready.notify_all()

    # ------------------------------------------------------------ 状态快照
    def get_jpeg(self, last_seq: int = -1, timeout: float = 2.0) -> tuple[bytes, int]:
        """等待「比 last_seq 更新」的帧；超时也返回当前帧，避免客户端空转占 CPU。"""
        with self._frame_ready:
            if self._jpeg_seq == last_seq:
                self._frame_ready.wait(timeout)
            return self._jpeg, self._jpeg_seq

    def _refresh_progress(self, now: float) -> None:
        if now - self._progress_t < 5.0:
            return
        self._progress_t = now
        try:
            self._progress_cache = dataset.progress()
        except Exception:
            pass

    def state(self) -> dict:
        with self._lock:
            w = self._writer
            # 暂停状态直接反映标志位，不等下一帧 —— 否则接口会短暂返回过时值
            gate_state = "paused" if self._paused else self._decision_state
            gate_reason = "已暂停" if self._paused else self._decision_reason
            gate_warnings = [] if self._paused else self._warnings
            gate_hints = [] if self._paused else self._hints
            # eta 的语义：还没法估算（0 帧 / 刚开）就是 None，不要输出 nan ——
            # nan 在 JSON 里是非法字面量，会让前端整页解析失败（见 _json_safe）
            eta = eta_seconds(w.count, self._target_of_current(), w.elapsed()) if w else None
            session = {
                "active": w is not None,
                "done": self._session_done,
                "label": w.label if w else "",
                "label_cn": seals.cn(w.label) if w else "",
                "bg_tag": w.bg_tag if w else "",
                "dist_tag": w.dist_tag if w else "",
                "count": w.count if w else 0,
                "target": self._target_of_current() if w else 0,
                "eta": round(eta, 1) if eta is not None and math.isfinite(eta) else None,
                "elapsed": round(w.elapsed(), 1) if w else 0.0,
                "session_id": w.session_id if w else "",
                "dir": str(w.dir) if w else "",
            }
            recognition = {
                "ready": self._clf is not None,
                "error": self._recog_error,
                "model": self.model_name,
                "backend": getattr(self._clf, "kind", "") if self._clf is not None else "",
                "feature_dim": getattr(self._clf, "in_dim", None) if self._clf is not None else None,
                "label": self._recog_label,
                "label_cn": seals.cn(self._recog_label) if self._recog_label else "",
                "confidence": round(self._recog_conf, 4),
                "stable": self._recog_stable,
                "window": self._recog_hist.maxlen,
                "top3": self._recog_top3,
            }
            plan = {
                "active": bool(self._plan_name),
                "name": self._plan_name,
                "idx": self._step_idx,
                "total": len(self._steps),
                "steps": [{
                    "label": s["label"], "label_cn": seals.cn(s["label"]),
                    "bg_tag": s["bg_tag"], "dist_tag": s["dist_tag"],
                    "target": s["target"], "count": s["count"], "done": s["done"],
                } for s in self._steps],
            }
            return {
                "server": {"uptime": round(time.time() - self._boot_time, 1)},
                "camera": {"open": self._camera_open, "width": self._width,
                           "height": self._height, "fps": round(self._fps, 1),
                           "ms": round(self._ms, 1), "error": self._error,
                           "index": self._camera_index_used,
                           "backend": self._camera_backend_name,
                           "blank": self._camera_blank},
                "hand": {"present": self._hand_present, "count": self._hand_count,
                         "handedness": self._handedness,
                         "score": round(self._hand_score, 3)},
                "gate": {"state": gate_state,
                         "state_cn": STATE_CN.get(gate_state, gate_state),
                         "reason": gate_reason,
                         "stable_run": self._stable_run,
                         "stable_need": self._gate.cfg.stable_frames,
                         "warnings": gate_warnings,
                         "hints": gate_hints,
                         "flicker": round(self._flicker, 3),
                         "effective_count": self._effective_count},
                "paused": self._paused,
                "recognition": recognition,
                "session": session,
                "plan": plan,
                "progress": self._progress_cache,
                "plans": {k: {"note": v["note"], "target": v["target"],
                              "steps": len(v["classes"]) * len(v["conditions"])}
                          for k, v in PLANS.items()},
                # 类别表由后端给出：前端不再硬编码一份，避免两边顺序/命名漂移
                "seals": [{"id": sid, "cn": seals.cn(sid), "mvp": sid in seals.MVP_IDS}
                          for sid in seals.ALL_IDS],
            }


# ================================================================ HTTP
def _json_safe(obj):
    """把 nan/inf 换成 null，保证输出是严格合法的 JSON。

    JSON 规范里没有 NaN/Infinity；浏览器（JSON.parse）和我们自己的
    dataset/前端都只接受合法 JSON。单跑 Python 看不出来，因为
    json.loads 默认是**容忍**这些非标准字面量的 —— 这正是它难发现的原因。
    """
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_json_safe(v) for v in obj]
    return obj


class Handler(BaseHTTPRequestHandler):
    worker: CaptureWorker = None          # type: ignore[assignment]
    server_version = "SealCollector/1.0"

    def log_message(self, fmt, *args):    # 静音访问日志（错误另有采集）
        pass

    def log_error(self, fmt, *args):
        log.warning("HTTP: " + fmt % args)

    # ------------------------------------------------------------ 工具
    def _json(self, obj, code: int = 200) -> None:
        # 为什么必须清洗：Python 的 json.dumps 默认把 nan/inf 写成裸 `NaN`/`Infinity`，
        # 这**不是合法 JSON**，浏览器 JSON.parse 会直接抛错。前端把解析异常当成了
        # 「连接失败」，于是 eta=NaN 时页面弹「采集服务已停止」，而服务其实好好的。
        # 捕获过一次真实事故：刚点「开始采集」、count=0 时 eta_seconds 返回 nan，
        # /api/state 变成非法 JSON，页面立刻显示服务未连接。
        try:
            body = json.dumps(_json_safe(obj), ensure_ascii=False,
                              allow_nan=False).encode("utf-8")
        except (TypeError, ValueError) as exc:
            # 兜底：宁可返回一个能解析的错误对象，也不要让连接直接断掉
            log.warning("响应序列化失败（%s: %s），降级为错误响应", type(exc).__name__, exc)
            code = 500
            body = json.dumps({"ok": False, "error": f"响应序列化失败: {exc}"},
                              ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _body(self) -> dict:
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if not n:
                return {}
            return json.loads(self.rfile.read(n).decode("utf-8") or "{}")
        except Exception:
            return {}

    def _html(self, path: Path) -> None:
        if not path.exists():
            self._json({"ok": False, "error": f"缺少页面文件 {path}"}, 500)
            return
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        # 前端经常在改，别让浏览器拿缓存里的旧页面（否则「改了没生效」很难查）
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.end_headers()
        self.wfile.write(body)

    # ------------------------------------------------------------ 路由
    def do_GET(self) -> None:
        p = urlparse(self.path).path
        if p in ("/", "/index.html", "/studio", "/studio.html"):
            self._html(STUDIO_FILE)
        elif p in ("/collector", "/collector.html"):
            self._html(COLLECTOR_FILE)
        elif p in ("/recognize", "/recognize.html"):
            self._html(RECOGNIZE_FILE)
        elif p == "/api/state":
            self._json(self.worker.state())
        elif p == "/api/check":
            target = self.worker.state()["session"]["target"] or 120
            self._json(dataset.check(target=target))
        elif p == "/api/progress":
            self._json(dataset.progress())
        elif p == "/stream.mjpg":
            self._stream()
        else:
            self._json({"ok": False, "error": "not found"}, 404)

    def _stream(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.end_headers()
        last_seq = -1
        idle = 0
        try:
            while True:
                jpeg, seq = self.worker.get_jpeg(last_seq)
                if not jpeg:
                    # 摄像头还没出过帧：必须 sleep，否则这里会变成 100% CPU 空转，
                    # 反过来把采集线程饿死，帧率掉到 1 FPS —— 曾经踩过这个坑
                    idle += 1
                    if idle % 100 == 1:
                        log.warning("视频流等待首帧（第 %d 次），摄像头可能未就绪", idle)
                    time.sleep(0.05)
                    continue
                if seq == last_seq:
                    idle += 1
                    time.sleep(0.02)
                    continue
                idle = 0
                last_seq = seq
                # 直接写 socket：不能在循环里再调 send_header/end_headers
                self.wfile.write(b"--frame\r\n")
                self.wfile.write(b"Content-Type: image/jpeg\r\n")
                self.wfile.write(f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii"))
                self.wfile.write(jpeg)
                self.wfile.write(b"\r\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError, OSError):
            return

    def do_POST(self) -> None:
        p = urlparse(self.path).path
        body = self._body()
        w = self.worker
        try:
            if p == "/api/session/start":
                label = seals.resolve(body.get("label", "zi"))
                r = w.start_session(label, body.get("bg_tag", "desk_day"),
                                    body.get("dist_tag", "mid"), body.get("target"))
            elif p == "/api/session/stop":
                r = w.stop()
            elif p == "/api/label":
                r = w.switch_label(seals.resolve(body.get("label", "zi")))
            elif p == "/api/pause":
                r = w.set_paused(bool(body.get("paused")))
            elif p == "/api/camera/next":
                r = w.switch_camera()
            elif p == "/api/plan/start":
                r = w.start_plan(body.get("plan", "mvp"), body.get("target") or None)
            elif p == "/api/plan/stop":
                r = w.stop()
            elif p == "/api/shutdown":
                # 可靠的优雅停止通道：不依赖 Ctrl+C，也不用点窗口的 ×
                log.info("收到停止请求（/api/shutdown），准备优雅退出")
                w.stop()
                self._json({"ok": True, "message": "服务正在停止，可以关闭页面了"})
                threading.Timer(0.4, self.server.shutdown).start()
                return
            else:
                self._json({"ok": False, "error": "not found"}, 404)
                return
        except SystemExit as exc:            # seals.resolve 失败
            self._json({"ok": False, "error": str(exc)}, 400)
            return
        except Exception as exc:
            self._json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, 500)
            return
        self._json(r)


# ================================================================ 入口
class CollectorServer(ThreadingHTTPServer):
    """把「请求处理出错」记进日志，而不是往控制台吐 traceback 后悄悄丢连接。"""

    daemon_threads = True
    # 关键：Windows 上 SO_REUSEADDR 允许两个进程绑同一端口（与 Linux 语义不同），
    # 会让两个实例同时"占有"8765、连接被随机分配 → 页面时好时坏 / 突然断开。
    # 关掉它：第二个实例 bind 会失败，main() 里就能顺延到下一个端口。
    allow_reuse_address = False

    def handle_error(self, request, client_address) -> None:
        import traceback

        log.warning("请求处理异常 client=%s\n%s", client_address,
                    traceback.format_exc(limit=4))


def main(argv=None) -> int:
    import console

    console.setup()
    ap = argparse.ArgumentParser(description="网页版结印数据采集")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--camera-backend", choices=["auto", "dshow", "msmf"], default="auto",
                    help="摄像头后端；auto 会依次尝试 DSHOW/MSMF，并自动跳过灰色占位设备")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--complexity", type=int, default=0, choices=[0, 1])
    ap.add_argument("--max-hands", type=int, default=2, choices=[1, 2],
                    help="最多检测几只手。结印多为双手合印，默认 2")
    ap.add_argument("--stable-frames", type=int, default=5)
    ap.add_argument("--interval", type=float, default=0.15)
    ap.add_argument("--model", default="seal_mlp.tflite",
                    help="识别模型文件名；默认优先 TFLite，缺失时自动读同名 .npz。"
                         "也可指定 seal_mlp_torch.npz（128 维）")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args(argv)

    log_path = setup_logging()

    # ---------- 启动 ----------
    # 曾经加过「单实例保护」：先网络探测端口，若发现已有实例就拒绝启动。
    # 那是错误的做法 —— 探测误判一次，使用者就被彻底挡住，只能改代码才能跑，
    # 而且日志里只留一句「已经有一个在运行」，完全无从下手。
    # 现在改为最笨但不会挡人的逻辑：**绑不上就换下一个端口，永远不拒绝启动。**
    cfg = GateConfig(stable_frames=args.stable_frames, interval=args.interval)
    worker = CaptureWorker(args.camera, args.width, args.height, args.complexity, cfg,
                           max_hands=args.max_hands, model_name=args.model,
                           camera_backend=args.camera_backend)
    worker.start()

    Handler.worker = worker
    httpd = None
    port = args.port
    for cand in range(args.port, args.port + 10):
        try:
            httpd = CollectorServer((args.host, cand), Handler)
            port = cand
            break
        except OSError as exc:
            log.warning("端口 %d 绑定失败(%s)，换下一个", cand, exc)
            print(f"[server] 端口 {cand} 被占用，换下一个…")
    if httpd is None:
        worker.shutdown()
        log.error("尝试 %d~%d 都绑定失败", args.port, args.port + 9)
        print(f"[server] ✗ 端口 {args.port}~{args.port + 9} 都被占用。")
        print("[server]   可能是别的程序占了这些端口，用 --port 指定一个空闲端口。")
        return 2
    if port != args.port:
        print(f"[server] 实际使用端口 {port}（{args.port} 被占用）")

    url = f"http://{args.host}:{port}/"

    log.info("服务已启动 %s (PID %d, port=%d, camera=%d, max_hands=%d, log=%s)",
             url, os.getpid(), port, args.camera, args.max_hands, log_path.name)

    print("=" * 58)
    print("  结印 · 采集与识别工作台")
    print("=" * 58)
    print(f"  工作台: {url}（采集 + 推理）")
    print(f"  旧版采集台: {url}collector.html")
    print(f"  旧版识别页: {url}recognize")
    print(f"  日志: {log_path}")
    print("  停止: Ctrl+C（关掉这个窗口 = 服务停止 = 网页显示断开）")
    if not STUDIO_FILE.exists():
        print(f"  ⚠ 缺少页面文件: {STUDIO_FILE}")
    print("=" * 58)

    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()

    # ---- 信号处理 ----
    # 曾经踩过的坑：把 SIGINT 换成一个「只写日志」的处理器，等于把 Ctrl+C 废掉。
    # 结果按 Ctrl+C 毫无反应，使用者只能点窗口的 ×，而 × 是强制终止进程 ——
    # 进程被硬杀，日志里没有"服务停止"，看起来就是"服务莫名其妙消失"。
    # 正确做法：SIGINT 保持默认（KeyboardInterrupt），SIGTERM 转成 KeyboardInterrupt。
    def _on_term(signum, frame):
        log.info("收到 SIGTERM(%s)，正在停止", signum)
        raise KeyboardInterrupt

    try:
        import signal

        signal.signal(signal.SIGTERM, _on_term)
    except Exception:
        pass

    stop_by_sigint = False

    # 未捕获异常也要落日志，否则崩溃现场就丢了
    def _hook(exc_type, exc, tb):
        log.error("未捕获异常（主线程）", exc_info=(exc_type, exc, tb))

    sys.excepthook = _hook
    threading.excepthook = lambda a: log.error(
        "未捕获异常（线程 %s）", a.thread.name if a.thread else "?",
        exc_info=(a.exc_type, a.exc_value, a.exc_traceback))

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        stop_by_sigint = True
        print("\n[server] 正在停止…")
        log.info("收到 Ctrl+C，正在停止")
    finally:
        log.info("服务停止（退出原因: %s）", "Ctrl+C" if stop_by_sigint else "正常结束")
        httpd.shutdown()
        httpd.server_close()
        worker.shutdown()
        worker.join(timeout=2.0)
    print(f"[server] 已停止（日志: {log_path}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
