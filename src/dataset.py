"""数据集质检与汇总。

对应 DESIGN.md §2.6「数据质检」：不过不训练。
同时修掉了 collect.py 里那句指向不存在脚本的提示。

子命令：
    python src/dataset.py check      # 质检（采集完必跑）
    python src/dataset.py progress   # 各类进度一览
    python src/dataset.py merge      # 合并所有会话到 data/merged.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import features  # noqa: E402
import seals  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"

# 质检阈值（与 DESIGN.md §2.6 一致）
BALANCE_MAX_RATIO = 1.5
MIN_SESSIONS_PER_CLASS = 3
DEDUPE_THRESHOLD = 0.01
DEDUPE_MAX_RATIO = 0.05
COORD_IN_RANGE_MIN = 0.99
# 手数一致性：某一类里「多数手数」的占比低于它就提示（采集阶段不拦截，事后统计）
HAND_COUNT_CONSISTENCY_MIN = 0.80


# ---------------------------------------------------------------- 读取
def iter_session_dirs(root: Path = DATA_RAW) -> list[Path]:
    if not root.exists():
        return []
    return sorted(p for p in root.iterdir() if p.is_dir() and (p / "samples.csv").exists())


def count_empty_sessions(root: Path = DATA_RAW) -> int:
    """空会话 = 一帧都没存到的会话。

    两种形态都算：
      * 有 meta.json 但 samples.csv 已被清理（正常收尾的空会话）
      * samples.csv 还在但是 0 字节（进程被硬杀，连表头都没来得及 flush）
    """
    if not root.exists():
        return 0
    n = 0
    for p in root.iterdir():
        if not p.is_dir():
            continue
        csv_p = p / "samples.csv"
        if (p / "meta.json").exists() or csv_p.exists():
            if not csv_p.exists() or csv_p.stat().st_size == 0:
                n += 1
    return n


def load_session(session_dir: Path) -> tuple[list[dict], dict]:
    rows: list[dict] = []
    with open(session_dir / "samples.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    meta = {}
    mp = session_dir / "meta.json"
    if mp.exists():
        try:
            meta = json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            meta = {}
    return rows, meta


def points_of(row: dict) -> np.ndarray:
    return np.array([[float(row[f"x{i}"]), float(row[f"y{i}"]), float(row[f"z{i}"])]
                     for i in range(features.N_POINTS)], dtype=np.float32)


def load_all(root: Path = DATA_RAW) -> list[dict]:
    """把所有会话读成 [(session_id, label, bg_tag, rows)] 结构。"""
    out = []
    for d in iter_session_dirs(root):
        rows, meta = load_session(d)
        if not rows:
            continue
        out.append({
            "session_id": rows[0].get("session_id", d.name),
            "dir": d,
            "label": rows[0].get("label", "?"),
            "bg_tag": rows[0].get("bg_tag", "unknown"),
            "dist_tag": rows[0].get("dist_tag", "unknown"),
            "rows": rows,
            "meta": meta,
        })
    return out


# ---------------------------------------------------------------- 统计
def progress(root: Path = DATA_RAW) -> dict:
    """各标签的帧数与会话数。"""
    by_label: dict[str, dict] = defaultdict(lambda: {"frames": 0, "sessions": 0, "bg_tags": set()})
    for s in load_all(root):
        e = by_label[s["label"]]
        e["frames"] += len(s["rows"])
        e["sessions"] += 1
        e["bg_tags"].add(s["bg_tag"])
    return {
        lab: {"frames": v["frames"], "sessions": v["sessions"], "bg_tags": sorted(v["bg_tags"])}
        for lab, v in by_label.items()
    }


def _dedupe_ratio(rows: list[dict]) -> tuple[float, int]:
    """相邻样本过于相似的比例（等效样本量虚高的信号）。"""
    if len(rows) < 2:
        return 0.0, 0
    dup = 0
    prev = features.normalize_from_points(points_of(rows[0]))
    for r in rows[1:]:
        cur = features.normalize_from_points(points_of(r))
        if features.sample_distance(prev, cur) < DEDUPE_THRESHOLD:
            dup += 1
        prev = cur
    return dup / (len(rows) - 1), dup


def check(root: Path = DATA_RAW, target: int = 120) -> dict:
    """执行全部质检项，返回结构化结果（CLI 与 Web 面板共用）。"""
    sessions = load_all(root)
    items: list[dict] = []

    def add(name: str, ok: bool, detail: str, level: str = "error") -> None:
        items.append({"name": name, "ok": bool(ok), "detail": detail,
                      "level": "ok" if ok else level})

    if not sessions:
        n_empty = count_empty_sessions(root)
        if n_empty:
            add("数据存在", False,
                f"{n_empty} 个空会话（跑了但 0 帧落盘）—— 确认手在画面内、"
                f"门控指示灯全绿、且已点「开始采集」")
        else:
            add("数据存在", False, "data/raw 下没有任何会话，先去采集")
        return {"ok": False, "items": items, "summary": {}, "target": target,
                "empty_sessions": n_empty}

    n_empty = count_empty_sessions(root)
    if n_empty:
        add("空会话", False,
            f"{n_empty} 个会话一帧都没存到（多半是没检测到手就结束了）", level="warn")

    by_label: dict[str, list[dict]] = defaultdict(list)
    for s in sessions:
        by_label[s["label"]].append(s)

    # 1) 类别均衡
    counts = {lab: sum(len(s["rows"]) for s in ss) for lab, ss in by_label.items()}
    lo, hi = min(counts.values()), max(counts.values())
    ratio = hi / max(1, lo)
    add("类别均衡", ratio <= BALANCE_MAX_RATIO,
        f"最大/最小 = {ratio:.2f}（阈值 ≤{BALANCE_MAX_RATIO}）"
        + ("" if ratio <= BALANCE_MAX_RATIO else f"；最少的是「{seals.cn(min(counts, key=counts.get))}」"))

    # 2) 会话覆盖（决定「按会话分组切分」是否可信）
    thin = [lab for lab, ss in by_label.items() if len(ss) < MIN_SESSIONS_PER_CLASS]
    add("会话覆盖", not thin,
        f"每类 ≥{MIN_SESSIONS_PER_CLASS} 个 session"
        + ("" if not thin else f"；不足的：{'、'.join(seals.cn(x) for x in thin)}"),
        level="warn")

    # 3) 缺失值
    nan_rows = 0
    for s in sessions:
        for r in s["rows"]:
            bad = False
            for i in range(features.N_POINTS):
                for a in ("x", "y", "z"):
                    v = r.get(f"{a}{i}")
                    if v is None or v == "":
                        bad = True
                        break
                    try:
                        float(v)
                    except (TypeError, ValueError):
                        bad = True
                        break
                if bad:
                    break
            if bad:
                nan_rows += 1
    add("缺失值", nan_rows == 0, f"{nan_rows} 条异常行")

    # 4) 坐标范围
    total = in_range = 0
    for s in sessions[:20]:                     # 抽样 20 个会话，避免全量太慢
        for r in s["rows"]:
            for i in range(features.N_POINTS):
                total += 1
                x, y = float(r[f"x{i}"]), float(r[f"y{i}"])
                if -0.05 <= x <= 1.05 and -0.05 <= y <= 1.05:
                    in_range += 1
    frac = in_range / max(1, total)
    add("坐标范围", frac >= COORD_IN_RANGE_MIN, f"在范围内比例 {frac * 100:.1f}%")

    # 5) 重复率
    worst = (0.0, "", 0)
    for s in sessions:
        r, dup = _dedupe_ratio(s["rows"])
        if r > worst[0]:
            worst = (r, s["session_id"], dup)
    add("重复率", worst[0] <= DEDUPE_MAX_RATIO,
        f"最高 {worst[0] * 100:.1f}%（阈值 ≤{DEDUPE_MAX_RATIO * 100:.0f}%）"
        + ("" if worst[0] <= DEDUPE_MAX_RATIO else f"；会话 {worst[1]} 有 {worst[2]} 帧过近"),
        level="warn")

    # 6) 每类是否达到目标
    short = {lab: c for lab, c in counts.items() if c < target}
    add("采集量", not short,
        "、".join(f"{seals.cn(l)} {c}/{target}" for l, c in counts.items())
        + ("" if not short else f"；还差 {'、'.join(seals.cn(x) for x in short)}"),
        level="warn")

    # 7) 条件覆盖（跨条件精度的前提）
    bg_all = sorted({s["bg_tag"] for s in sessions})
    add("条件覆盖", len(bg_all) >= 2,
        f"已覆盖背景/光照：{'、'.join(bg_all)}"
        + ("" if len(bg_all) >= 2 else "；只有 1 种条件，跨条件精度将无法评估"),
        level="warn")

    # 8) 手数一致性：采集阶段允许手数抖动（不拦），但必须能事后发现
    hc_by_label: dict[str, Counter] = defaultdict(Counter)
    for s in sessions:
        for r in s["rows"]:
            hc_by_label[s["label"]][str(r.get("hand_count") or "1")] += 1
    mixed: list[str] = []
    parts: list[str] = []
    for lab, cnt in sorted(hc_by_label.items()):
        total_c = sum(cnt.values())
        top_n, top_c = cnt.most_common(1)[0]
        ratio = top_c / max(1, total_c)
        parts.append(f"{seals.cn(lab)} {top_n}只占{ratio * 100:.0f}%")
        if ratio < HAND_COUNT_CONSISTENCY_MIN:
            mixed.append(f"{seals.cn(lab)}({ratio * 100:.0f}%)")
    detail = "；".join(parts) if parts else "—"
    if mixed:
        detail += f"；抖动严重的类别：{'、'.join(mixed)}，建议两手分开些补采"
    add("手数一致性", not mixed, detail, level="warn")

    errors = [i for i in items if not i["ok"] and i["level"] == "error"]
    warns = [i for i in items if not i["ok"] and i["level"] == "warn"]
    return {
        "ok": not errors,
        "items": items,
        "errors": len(errors),
        "warnings": len(warns),
        "target": target,
        "summary": {lab: {"frames": c, "sessions": len(by_label[lab])} for lab, c in counts.items()},
        "bg_tags": bg_all,
    }


def merge(root: Path = DATA_RAW, out: Path | None = None) -> tuple[Path, int]:
    """把全部会话合并成一个 CSV，保留 session_id（后续按会话分组切分要用）。"""
    from collect import CSV_COLUMNS

    out = out or (PROJECT_ROOT / "data" / "merged.csv")
    sessions = load_all(root)
    n = 0
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        w.writeheader()
        for s in sessions:
            for r in s["rows"]:
                w.writerow({k: r.get(k, "") for k in CSV_COLUMNS})
                n += 1
    return out, n


# ---------------------------------------------------------------- CLI
def main(argv=None) -> int:
    import console

    console.setup()
    ap = argparse.ArgumentParser(description="数据集质检与汇总")
    ap.add_argument("cmd", nargs="?", default="check", choices=["check", "progress", "merge"])
    ap.add_argument("--target", type=int, default=120, help="每类目标帧数")
    args = ap.parse_args(argv)

    if args.cmd == "progress":
        p = progress()
        if not p:
            print("[dataset] 还没有任何采集数据")
            return 1
        print(f"{'类别':<6}{'帧数':>8}{'会话':>6}  条件")
        for lab, v in sorted(p.items(), key=lambda kv: -kv[1]["frames"]):
            print(f"{seals.cn(lab):<6}{v['frames']:>8}{v['sessions']:>6}  {'、'.join(v['bg_tags'])}")
        return 0

    if args.cmd == "merge":
        out, n = merge()
        print(f"[dataset] 已合并 {n} 行 → {out}")
        return 0

    r = check(target=args.target)
    print("=" * 60)
    print(" 数据集质检")
    print("=" * 60)
    for it in r["items"]:
        mark = {"ok": "✅", "warn": "⚠", "error": "❌"}[it["level"]]
        print(f"  {mark} {it['name']:<8} {it['detail']}")
    print("-" * 60)
    if r["ok"]:
        print(f"✅ 通过（{r['warnings']} 条提示）" if r["warnings"] else "✅ 全部通过")
    else:
        print(f"❌ 未通过：{r['errors']} 项必须修")
    print("=" * 60)
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
