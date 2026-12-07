"""结印数据采集。

两种使用方式，**共用同一份门控逻辑**（`Gate` 类）：
  1) 桌面窗口版：python src/collect.py --label zi
  2) 网页版：   python src/server.py  → 浏览器里点选（推荐给孩子用）

设计要点（对应 DESIGN.md §2.4）：
  * 稳定性门控：连续 N 帧关键点稳定才计数，挡掉运动模糊的坏样本
  * 自动去重：与上一个已存样本太像就跳过
  * 增量落盘：每存一帧就 flush，崩溃不丢数据
  * 会话归档：每次运行一个 session_id —— 这是「按会话分组切分」的基础
  * 三态提示：明确告诉使用者「正在存 / 还没稳定 / 被拦住了」，屏幕不许撒谎
  * 计划模式：一条命令按协议串行采完全部「类别 × 条件」，不靠人记

用法：
    python src/collect.py --label zi --target 120 --bg-tag desk_day
    python src/collect.py --plan mvp            # 4类 × 2条件 串行采完
    python src/collect.py --label zi --synthetic 40   # 无摄像头自检
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import drawing  # noqa: E402
import features  # noqa: E402
import seals  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"

COORD_COLUMNS = [f"{axis}{i}" for i in range(features.N_POINTS) for axis in ("x", "y", "z")]
# 第二只手的列（后缀 2_），没有第二只手时留空字符串。
# 主手列 x0..z20 **保持原样**，所以旧 CSV 与按主手取特征的下游代码不受影响。
SECOND_COORD_COLUMNS = [f"{axis}2_{i}" for i in range(features.N_POINTS) for axis in ("x", "y", "z")]
CSV_COLUMNS = [
    "session_id", "frame_id", "label", "hand_count",
    "handedness", "handedness2", "det_score", "det_score2",
    "bg_tag", "dist_tag",
] + COORD_COLUMNS + SECOND_COORD_COLUMNS

# 采集计划：把 DESIGN.md §2.5 的协议写进程序，而不是靠人记
PLANS: dict[str, dict] = {
    "mvp": {
        "classes": ["zi", "chou", "yin", "none"],
        "conditions": [("desk_day", "mid"), ("desk_night", "mid")],
        "target": 120,
        "note": "MVP：4 类 × 2 条件 = 8 轮",
    },
    "full": {
        "classes": [sid for sid, _ in seals.SEALS],
        "conditions": [("desk_day", "mid")],
        "target": 120,
        "note": "完整 12 印 × 1 条件 = 12 轮",
    },
}


# ---------------------------------------------------------------- 会话写入
@dataclass
class SessionWriter:
    """一个采集会话 = 一个目录 = 一个 session_id。"""

    label: str
    bg_tag: str = "unknown"
    dist_tag: str = "mid"
    root: Path = DATA_RAW
    session_id: str = field(default="")
    count: int = 0
    started_at: float = field(default_factory=time.time)
    _file: object = field(default=None, repr=False)
    _writer: object = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if not self.session_id:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.session_id = f"session_{stamp}_{self.label}"
        self.dir = self.root / self.session_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.dir / "samples.csv"
        is_new = not self.csv_path.exists()
        self._file = open(self.csv_path, "a", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=CSV_COLUMNS)
        if is_new:
            self._writer.writeheader()
            self._file.flush()      # 立刻落盘：否则进程被硬杀时会留下 0 字节 CSV

    def add(self, points, handedness: str, score: float, second=None) -> None:
        """写入一帧。second 为第二只手（HandData 或 None）。

        主手的 63 列沿用旧格式；第二只手写进 `*2_*` 列，没有就留空。
        """
        pts = np.asarray(points, dtype=np.float32).reshape(-1)
        row = {
            "session_id": self.session_id,
            "frame_id": self.count,
            "label": self.label,
            "hand_count": 2 if second is not None else 1,
            "handedness": handedness,
            "handedness2": second.handedness if second is not None else "",
            "det_score": round(float(score), 5),
            "det_score2": round(float(second.score), 5) if second is not None else "",
            "bg_tag": self.bg_tag,
            "dist_tag": self.dist_tag,
        }
        for name, value in zip(COORD_COLUMNS, pts):
            row[name] = round(float(value), 6)
        if second is not None:
            sec = np.asarray(second.points, dtype=np.float32).reshape(-1)
            for name, value in zip(SECOND_COORD_COLUMNS, sec):
                row[name] = round(float(value), 6)
        else:
            for name in SECOND_COORD_COLUMNS:
                row[name] = ""
        self._writer.writerow(row)
        self._file.flush()          # 增量落盘：崩溃不丢已采集的样本
        self.count += 1

    def elapsed(self) -> float:
        return max(1e-6, time.time() - self.started_at)

    def close(self, extra: dict | None = None) -> None:
        meta = {
            "session_id": self.session_id,
            "label": self.label,
            "label_cn": seals.cn(self.label),
            "bg_tag": self.bg_tag,
            "dist_tag": self.dist_tag,
            "samples": self.count,
            "elapsed_sec": round(self.elapsed(), 1),
            "closed_at": datetime.now().isoformat(timespec="seconds"),
        }
        if extra:
            meta.update(extra)
        if self._file is not None:
            self._file.close()
            self._file = None
        if self.count == 0:
            # 空会话不留空 CSV（会干扰质检统计），但保留 meta.json 作为记录
            meta["empty"] = True
            try:
                self.csv_path.unlink(missing_ok=True)
            except Exception:
                pass
        (self.dir / "meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def __enter__(self) -> "SessionWriter":
        return self

    def __exit__(self, *exc) -> None:
        if self._file is not None:
            self.close()


# ---------------------------------------------------------------- 门控
@dataclass
class GateConfig:
    stable_frames: int = 5           # 连续稳定帧数
    interval: float = 0.15           # 存盘最小间隔（秒）
    min_score: float = 0.70          # 检测置信度下限
    min_hand_size: float = 0.18      # 手框短边占画面比例下限（太小=太远）
    stable_threshold: float = 0.06   # 相对位移阈值
    dedupe_dist: float = 0.01        # 与上一样本的 63 维距离小于此值则跳过
    canonical_hand: str = "Right"    # 规范手性；空串表示不限
    count_vote_k: int = 9            # 手数平滑窗口：最近 K 帧取多数票
    count_flicker_warn: float = 0.30  # 手数抖动比例超过它才给提示（不拦）
    match_max_dist: float = 0.25     # 腕点配对的最大距离（画面宽的比例）


# 手数抖动提示阈值（HUD 用；与 GateConfig.count_flicker_warn 保持一致）
FLICKER_WARN_DEFAULT = 0.30


# 门控状态：桌面 HUD 与网页界面显示同一套值
STATE_CN = {
    "idle": "未开始",
    "nohand": "把手放进框里",
    "warning": "质量不达标",
    "unstable": "手不稳",
    "countjitter": "手数抖动（跳过本帧）",
    "saving": "正在采集",
    "paused": "已暂停",
}


def quality_warnings(hand, cfg: GateConfig, hand_count: int = 1) -> list[str]:
    """**会拦住存盘**的质量问题（中文动作建议，不说技术词）。

    注意：手数抖动**不在这里** —— 它只提示不拦截，原因见 Gate 的说明。
    """
    out: list[str] = []
    if hand.score < cfg.min_score:
        out.append("看不太清，光再亮一点")
    if hand.hand_size() < cfg.min_hand_size:
        out.append("手太小，靠近一点")
    x0, y0, x1, y1 = hand.bbox()
    if x0 < 0.02 or y0 < 0.02 or x1 > 0.98 or y1 > 0.98:
        out.append("手出画了，往中间挪一点")
    # 手性只在「单手」时校验：双手时必然有一只被判成 Left，无条件校验会一直误报
    if cfg.canonical_hand and hand_count == 1 and hand.handedness != cfg.canonical_hand:
        out.append(f"请用{('右' if cfg.canonical_hand == 'Right' else '左')}手")
    return out


@dataclass
class GateDecision:
    """本帧的门控结论。saving=True 时调用方**必须**落盘（Gate 内部已记账）。

    区分两类反馈：
        warnings  会拦住存盘，必须先解决
        hints     只是提醒（手数抖动、手没动等），**不拦**
    """
    state: str
    save: bool
    warnings: list[str] = field(default_factory=list)
    hints: list[str] = field(default_factory=list)
    note: str = ""
    stable_run: int = 0
    stable_need: int = 5
    reason: str = ""        # 未保存的具体原因，供界面显示
    hand_count: int = 0     # 本帧原始检测到几只
    effective_count: int = 0   # 手数平滑后的值（界面与统计以它为准）
    flicker: float = 0.0    # 手数抖动比例 0~1

    @property
    def state_cn(self) -> str:
        return STATE_CN.get(self.state, self.state)


class Gate:
    """采集门控（单一真源，桌面版与网页版共用）。

    每帧调用一次 update(hands)；返回 save=True 就落盘。
    hands 可以是 HandData 列表、单个 HandData、或 None/空列表。

    ## 关于「手数抖动」的处理（重要，记录一次设计修正）

    MediaPipe 在两手靠得近时会时好时坏地只返回一只手（实测：重叠 >35% 就退化）。
    最初的做法是「手数与本轮基准不同就不存盘」，结果快速抖动时几乎每帧都被拦掉，
    根本采不到数据 —— 这是设计错误。

    现在的做法：
      1. **手数平滑**：最近 count_vote_k 帧取多数票得到 effective_count，
         1~2 帧的抖动直接被吸收，不影响判定；
      2. **抖动只提示不拦截**：flicker 比例超过阈值时给一条 hint，
         存盘照常进行；
      3. **稳定性判定改为逐手比对**：每只手与自己上一帧的同序号手比较，
         手数一变就重新起算（本来就该重算），但不会就此判定"不稳定"而卡死；
      4. 每帧的原始 hand_count 都会写进 CSV，训练前可以用 dataset check 统计，
         把「抖动严重」的类挑出来单独处理（补充采集或改姿势），而不是拦住采集。

    设计原则：**采样阶段宁可多存、标注清楚，也不要在现场把使用者卡死。**
    """

    def __init__(self, cfg: GateConfig | None = None) -> None:
        self.cfg = cfg or GateConfig()
        self.reset()

    def reset(self) -> None:
        self.prev_points_list: list | None = None
        self.stable_run = 0
        self.last_save_t = 0.0
        self.last_saved_vec = None
        self.session_hands: int | None = None     # 本轮首笔落盘时的手数（仅用于提示）
        self._count_hist: deque[int] = deque(maxlen=self.cfg.count_vote_k)
        self.effective_count = 0
        self.flicker = 0.0

    # ---------------------------------------------------------- 手数平滑
    def _smooth_count(self, raw: int) -> int:
        hist = self._count_hist
        hist.append(raw)
        if len(hist) < 3:
            self.effective_count = raw
            self.flicker = 0.0
            return raw
        # 多数票；平票时保持上一次的有效值，避免边界上反复跳
        counts = Counter(hist)
        best, best_n = max(counts.items(), key=lambda kv: (kv[1], kv[0] == self.effective_count))
        self.effective_count = best
        self.flicker = 1.0 - best_n / len(hist)
        return best

    # ---------------------------------------------------------- 稳定性
    def _tracked_stable(self, hands) -> bool:
        """按**腕点最近邻**把本帧的手和上一帧的手配对，再判断是否稳定。

        为什么不能直接按序号比：MediaPipe 的手数会抖动（实测两手靠太近时
        时会丢一只），一旦手数变化，按序号比对就会拿不同的手去比，
        位移突然变大 -> 稳定计数清零 -> 永远凑不满帧数 -> 采不到数据。

        配对之后：
          * 只在「同一只手」之间比位移，手数变化不再打断稳定链；
          * 配对上的手如果确实在动，仍然判定为不稳定（这是真实的手抖）；
          * 没有任何手能配上（整幅画面换手了）则重新起算。
        """
        prev = self.prev_points_list
        if not prev:
            return False
        used: set[int] = set()
        matched = 0
        for h in hands:
            cur_wrist = h.points[features.WRIST]
            best_i, best_d = -1, 1e9
            for i, p in enumerate(prev):
                if i in used:
                    continue
                d = float(np.linalg.norm(cur_wrist - p[features.WRIST]))
                if d < best_d:
                    best_i, best_d = i, d
            # 腕点相距超过画面宽的 25%，认为不是同一只手
            if best_i < 0 or best_d > self.cfg.match_max_dist:
                continue
            used.add(best_i)
            if not features.is_stable(prev[best_i], h.points, self.cfg.stable_threshold):
                return False          # 配上了但在动 -> 真不稳
            matched += 1
        return matched > 0

    def update(self, hands, now: float, paused: bool = False) -> GateDecision:
        cfg = self.cfg
        if hands is None:
            hands = []
        elif not isinstance(hands, (list, tuple)):
            hands = [hands]
        raw_count = len(hands)

        if paused:
            self.prev_points_list = None
            self.stable_run = 0
            self._count_hist.clear()
            return GateDecision("paused", False, stable_run=self.stable_run,
                                stable_need=cfg.stable_frames, reason="已暂停",
                                hand_count=raw_count)

        if raw_count == 0:
            self.prev_points_list = None
            self.stable_run = 0
            self._count_hist.clear()
            self.effective_count = 0
            self.flicker = 0.0
            return GateDecision("nohand", False, stable_run=0,
                                stable_need=cfg.stable_frames, reason="没有检测到手",
                                hand_count=0)
        hands = list(hands)
        primary = hands[0]
        eff = self._smooth_count(raw_count)

        # 稳定性：腕点配对后比较（手数抖动不再打断稳定链）
        if self._tracked_stable(hands):
            self.stable_run += 1
        else:
            self.stable_run = 0
        self.prev_points_list = [h.points for h in hands]

        warnings = quality_warnings(primary, cfg, raw_count)
        base = GateDecision("saving", False, warnings=warnings, stable_run=self.stable_run,
                            stable_need=cfg.stable_frames, hand_count=raw_count,
                            effective_count=eff, flicker=round(self.flicker, 3))

        # 抖动提示（不拦）
        if self.flicker > cfg.count_flicker_warn:
            base.hints.append(f"手数在 1/2 只之间抖动 {self.flicker * 100:.0f}%"
                              f"（多数为 {eff} 只）— 两手稍微分开一点会更稳")
        if self.session_hands is not None and eff != self.session_hands:
            base.hints.append(f"本轮已按 {self.session_hands} 只手采集，"
                              f"当前多数票是 {eff} 只 — 建议结束本轮重新开始")

        if warnings:
            base.state, base.reason = "warning", warnings[0]
            return base
        if self.stable_run + 1 < cfg.stable_frames:
            base.state = "unstable"
            base.reason = (f"需要连续 {cfg.stable_frames} 帧稳定，"
                           f"当前 {self.stable_run}/{cfg.stable_frames}")
            return base
        # 多数票优先：只存「与多数手数一致」的帧，保证同类样本在手数上尽量一致。
        # 注意这是**跳过**而不是拦截 —— 稳定链不会因此清零，很快就能继续存。
        if raw_count != eff:
            base.state = "countjitter"
            base.reason = f"手数抖动（本帧 {raw_count} 只，多数票 {eff} 只）— 跳过本帧，不影响继续采集"
            return base
        if (now - self.last_save_t) < cfg.interval:
            base.reason = "冷却中"
            return base

        # 去重：用「双手特征」比较，否则只换第二只手的变化会被误判为「手没动」
        second = hands[1] if len(hands) > 1 else None
        vec = features.normalize_pair(primary.points,
                                      second.points if second is not None else None)
        if self.last_saved_vec is not None and \
                features.sample_distance(vec, self.last_saved_vec) <= cfg.dedupe_dist:
            base.note = "手没动，换个姿势重拍"
            base.hints.append(base.note)
            base.reason = base.note
            return base

        self.last_saved_vec = vec
        self.last_save_t = now
        if self.session_hands is None:
            self.session_hands = eff      # 首笔落盘时的有效手数（只作提示基准）
        base.save = True
        base.reason = ""
        return base


# ---------------------------------------------------------------- 计划
def build_plan(name: str, target: int | None = None) -> list[dict]:
    """把计划展开成有序步骤列表。

    排序：**条件在外层、类别在内层** —— 一个光照/背景条件下把全部类别采完，
    再换下一个条件。这样现场只需开关一次灯，而不是每采一个印就换一次光。
    """
    plan = PLANS[name]
    steps: list[dict] = []
    for bg_tag, dist_tag in plan["conditions"]:
        for label in plan["classes"]:
            steps.append({
                "label": label,
                "bg_tag": bg_tag,
                "dist_tag": dist_tag,
                "target": target or plan["target"],
                "count": 0,
                "done": False,
            })
    return steps


def eta_seconds(count: int, target: int, elapsed: float) -> float:
    """按当前速率估算还需要多久。"""
    if count <= 0 or elapsed <= 0:
        return float("nan")
    rate = count / elapsed                      # 帧/秒
    return max(0.0, (target - count) / max(1e-6, rate))


# ---------------------------------------------------------------- 桌面版
def _open_camera(args):
    import cv2

    backend = cv2.CAP_DSHOW if sys.platform == "win32" else 0
    cap = cv2.VideoCapture(args.camera, backend)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    return cap


def run_camera(args) -> int:
    import cv2

    from hands import HandTracker

    cap = _open_camera(args)
    if cap is None:
        print(f"[collect] ✗ 打不开摄像头 {args.camera}。换 --camera 试 1，或先跑 selftest.py")
        print("[collect]   更推荐网页版：python src/server.py")
        return 2

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or args.width
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or args.height

    cfg = GateConfig(
        stable_frames=args.stable_frames,
        interval=args.interval,
        min_score=args.min_score,
        stable_threshold=args.stable_threshold,
        dedupe_dist=args.dedupe_dist,
        canonical_hand="" if args.any_hand else args.canonical_hand,
    )
    gate = Gate(cfg)

    # 计划模式 or 单类别模式
    if args.plan:
        steps = build_plan(args.plan, args.target)
        print(f"[collect] 计划 {args.plan}：{PLANS[args.plan]['note']}，共 {len(steps)} 步")
    else:
        steps = [{"label": args.label, "bg_tag": args.bg_tag, "dist_tag": args.dist_tag,
                  "target": args.target, "count": 0, "done": False}]

    step_idx = 0
    writer = SessionWriter(label=steps[0]["label"], bg_tag=steps[0]["bg_tag"],
                           dist_tag=steps[0]["dist_tag"])
    gate.reset()
    print(f"[collect] 第 1/{len(steps)} 步：{seals.cn(steps[0]['label'])} "
          f"[{steps[0]['bg_tag']}] → {writer.dir}")

    # 快捷键切类别（1~9）
    hotkeys = {ord(str(i + 1)): sid for i, sid in enumerate(seals.ALL_IDS[:9])}

    paused = False
    frames = 0
    try:
        with HandTracker(max_hands=args.max_hands, model_complexity=args.complexity) as tracker:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("[collect] ✗ 读帧失败")
                    break
                frames += 1
                if not args.no_mirror:
                    frame = cv2.flip(frame, 1)   # 镜像：符合 MediaPipe 的 selfie 手性假设
                display = frame.copy()
                hands = tracker.process(frame)
                primary = hands[0] if hands else None
                second = hands[1] if len(hands) > 1 else None
                now = time.time()

                decision = gate.update(hands, now, paused)
                for h in hands:
                    drawing.draw_skeleton(display, h.points, thickness=2)
                    drawing.draw_hand_box(
                        display, h.points,
                        drawing.OK_RGB if decision.state == "saving" else drawing.WARN_RGB)
                if decision.save and primary is not None:
                    writer.add(primary.points, primary.handedness, primary.score, second)
                    steps[step_idx]["count"] = writer.count

                cur = steps[step_idx]
                _draw_hud(display, cur, writer, decision, len(steps), step_idx + 1,
                          paused, args.plan)

                # 达到目标 → 进入下一步
                if writer.count >= cur["target"]:
                    steps[step_idx]["done"] = True
                    writer.close({"resolution": [w, h]})
                    print(f"[collect] ✅ 第 {step_idx + 1} 步完成："
                          f"{seals.cn(cur['label'])} {cur['count']} 帧")
                    step_idx += 1
                    if step_idx >= len(steps):
                        print("[collect] 🎉 计划全部完成")
                        cv2.imshow("collect", display)
                        cv2.waitKey(400)
                        break
                    nxt = steps[step_idx]
                    writer = SessionWriter(label=nxt["label"], bg_tag=nxt["bg_tag"],
                                           dist_tag=nxt["dist_tag"])
                    gate.reset()
                    print(f"[collect] 第 {step_idx + 1}/{len(steps)} 步："
                          f"{seals.cn(nxt['label'])} [{nxt['bg_tag']}] → {writer.dir}")
                    continue

                cv2.imshow("collect", display)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
                if key == ord("p"):
                    paused = not paused
                elif key in hotkeys and hotkeys[key] != writer.label:
                    # 热键切类别：不退出程序，直接换会话
                    writer.close({"resolution": [w, h], "switched_by_hotkey": True})
                    print(f"[collect] 切换类别 → {seals.cn(hotkeys[key])}"
                          f"（上一会话存了 {writer.count} 帧）")
                    steps[step_idx]["label"] = hotkeys[key]
                    writer = SessionWriter(label=hotkeys[key],
                                           bg_tag=steps[step_idx]["bg_tag"],
                                           dist_tag=steps[step_idx]["dist_tag"])
                    gate.reset()
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if writer._file is not None:
            writer.close({"resolution": [w, h], "camera_index": args.camera,
                          "frames_seen": frames})

    print(f"[collect] 本次会话：{writer.count} 帧 → {writer.csv_path}")
    _print_quality_summary()
    return 0 if writer.count > 0 else 1


def _print_quality_summary() -> None:
    """采完立刻质检 —— 而不是让人再记一条命令。"""
    try:
        import dataset

        r = dataset.check()
        errs = [i for i in r["items"] if not i["ok"] and i["level"] == "error"]
        warns = [i for i in r["items"] if not i["ok"] and i["level"] == "warn"]
        print("\n[质检] " + ("通过" if r["ok"] else "未通过") +
              f"（{len(errs)} 项错误 / {len(warns)} 项提示）")
        for it in errs + warns:
            mark = "❌" if it["level"] == "error" else "⚠"
            print(f"  {mark} {it['name']}：{it['detail']}")
    except Exception as exc:
        print(f"[质检] 跳过（{type(exc).__name__}: {exc}）")


def _draw_hud(img, step, writer, decision, n_steps, step_no, paused, plan_name) -> None:
    """桌面 HUD：目标印 / 进度 / 三态门控 / ETA。"""
    import cv2

    h, w = img.shape[:2]
    drawing.panel(img, (0, 0, w, 132), alpha=0.55)
    drawing.draw_seal_glyph(img, seals.cn(step["label"]), step["label"], top_left=(24, 20))

    x = 232
    drawing.text(img, "已采集", (x, 24), 17, drawing.DIM)
    drawing.text(img, f"{writer.count} / {step['target']}", (x, 44), 26, drawing.INK)

    ratio = min(1.0, writer.count / max(1, step["target"]))
    bar_w = 250
    x0, y0 = x, 84
    cv2.rectangle(img, (x0, y0), (x0 + bar_w, y0 + 10), (34, 44, 56), -1)
    cv2.rectangle(img, (x0, y0), (x0 + int(bar_w * ratio), y0 + 10),
                  features.bgr(drawing.OK_RGB if ratio >= 1 else drawing.GOLD_RGB), -1)

    eta = eta_seconds(writer.count, step["target"], writer.elapsed())
    eta_s = f"还需 {eta:.0f}s" if eta == eta and writer.count else ""
    if decision.effective_count:
        hands_s = f"{decision.effective_count}只手"
        if decision.flicker > FLICKER_WARN_DEFAULT:
            hands_s += f"(抖{decision.flicker * 100:.0f}%)"
    else:
        hands_s = "无手"
    drawing.text(img, f"{step['bg_tag']} · {eta_s}", (x + bar_w + 20, 24), 16, drawing.DIM)
    drawing.text(img, hands_s, (x + bar_w + 150, 24), 16,
                 drawing.OK_RGB if decision.effective_count >= 2 else drawing.MUTE)
    if plan_name:
        drawing.text(img, f"第 {step_no}/{n_steps} 步", (x + bar_w + 20, 46), 16, drawing.GOLD_RGB)
    drawing.text(img, f"稳定 {decision.stable_run + 1 if decision.state == 'saving' else decision.stable_run}"
                      f"/{decision.stable_need}",
                 (x + bar_w + 20, 68), 16,
                 drawing.OK_RGB if decision.stable_run + 1 >= decision.stable_need else drawing.DIM)

    # 三态提示：屏幕不许撒谎
    color = {"saving": drawing.OK_RGB, "unstable": drawing.WARN_RGB,
             "warning": drawing.WARN_RGB, "paused": drawing.WARN_RGB,
             "nohand": drawing.DIM}.get(decision.state, drawing.DIM)
    msg = decision.state_cn
    hint_color = color
    if decision.warnings:
        msg = " / ".join(decision.warnings[:2])          # 拦截类：黄色
    elif decision.hints:
        msg = " / ".join(decision.hints[:1])             # 提示类：不拦，用暗色
        hint_color = drawing.MUTE if decision.state == "saving" else color
    elif decision.state == "saving":
        msg += " · 保持住"
    elif decision.reason:
        msg += f" · {decision.reason}"
    drawing.text(img, f"● {msg}", (x, 104), 18, hint_color)

    drawing.text(img, "Q 退出 · P 暂停 · 1-9 切类别", (w - 24, h - 16), 15, drawing.MUTE, anchor="rb")


# ---------------------------------------------------------------- 无摄像头自检
def run_synthetic(args) -> int:
    """直接造关键点走完整条落盘路径。写入 data/_selftest/synthetic，不进 data/raw。"""
    gate = Gate(GateConfig(stable_frames=3, interval=0.02))
    writer = SessionWriter(
        label=args.label, bg_tag=args.bg_tag, dist_tag=args.dist_tag,
        root=PROJECT_ROOT / "data" / "_selftest" / "synthetic",
    )
    rng = np.random.default_rng(42)
    base = np.asarray(features.GOLDEN_LANDMARKS, dtype=np.float32)
    t = 0.0
    for _ in range(args.synthetic * 4):
        pts = base + rng.normal(0, 0.004, size=base.shape).astype(np.float32)
        hand = type("H", (), {})()          # 轻量替身，避免依赖 HandData
        hand.points = pts
        hand.handedness = "Right"
        hand.score = 0.97
        hand.hand_size = lambda: 0.55
        hand.bbox = lambda: (0.2, 0.2, 0.8, 0.9)
        hand.vector = features.normalize_from_points(pts)
        t += 0.04
        d = gate.update(hand, t)
        if d.save:
            writer.add(pts, "Right", 0.97)
        if writer.count >= args.synthetic:
            break
    writer.close({"synthetic": True, "note": "无摄像头自检数据，勿用于训练"})
    print(f"[collect:synthetic] 写入 {writer.count} 帧 → {writer.csv_path}")
    print(f"[collect:synthetic] 列数={len(CSV_COLUMNS)}")
    ok = writer.count >= args.synthetic
    print(f"[collect:synthetic] 门控按预期放行 {writer.count}/{args.synthetic} 帧 "
          f"{'✅' if ok else '❌'}")
    return 0 if ok else 1


# ---------------------------------------------------------------- CLI
def main(argv=None) -> int:
    import console

    console.setup()
    ap = argparse.ArgumentParser(description="结印数据采集（桌面版）")
    ap.add_argument("--label", default="zi", help=f"类别 id 或汉字。可用: {', '.join(seals.ALL_IDS)}")
    ap.add_argument("--target", type=int, default=120, help="每步目标帧数")
    ap.add_argument("--plan", default="", choices=[""] + list(PLANS), help="串行采集计划")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--complexity", type=int, default=0, choices=[0, 1])
    ap.add_argument("--max-hands", type=int, default=2, choices=[1, 2],
                    help="最多检测几只手。结印多为双手合印，默认 2")
    ap.add_argument("--interval", type=float, default=0.15)
    ap.add_argument("--stable-frames", type=int, default=5)
    ap.add_argument("--stable-threshold", type=float, default=0.06)
    ap.add_argument("--min-score", type=float, default=0.70)
    ap.add_argument("--dedupe-dist", type=float, default=0.01)
    ap.add_argument("--canonical-hand", default="Right", choices=["Right", "Left"])
    ap.add_argument("--any-hand", action="store_true")
    ap.add_argument("--no-mirror", action="store_true")
    ap.add_argument("--bg-tag", default="desk_day", help="背景/光照条件，如 desk_day / desk_night")
    ap.add_argument("--dist-tag", default="mid", choices=["near", "mid", "far"])
    ap.add_argument("--synthetic", type=int, default=0)
    args = ap.parse_args(argv)
    args.label = seals.resolve(args.label)

    if args.synthetic:
        return run_synthetic(args)
    return run_camera(args)


if __name__ == "__main__":
    raise SystemExit(main())
