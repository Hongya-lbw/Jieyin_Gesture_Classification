"""训练结印分类器（DESIGN.md §3）。

用法：
    python src/train.py                          # 完整训练 + 评估 + 导出
    python src/train.py --features 128           # 强制双手 128 维
    python src/train.py --epochs 60 --augment 2  # 快速试跑
    python src/train.py --out models             # 指定产物目录

产物（models/）：
    seal_mlp.keras / seal_mlp.tflite   主力模型（含结构 / 量化推理用）
    labels.json                       类别顺序（唯一真源，推理只读它）
    norm_stats.json                   训练集 mean/std（推理必须用同一份）
    metrics.json                      精度 / 逐类召回 / 混淆矩阵 / 切分说明
    history.json                      逐 epoch 训练曲线
    splits.json                       每个 split 的会话清单
    confusion.png                     混淆矩阵图（展板素材）

几条不能省的规矩（否则现场必翻车）：
  1) 划分**按会话**；同一会话的 120 帧共享灯/墙/手，随机切会虚高 5~15 个点。
     数据里某类只有 1 个会话时退化为**逐类分层切分**，并在 metrics.json 里
     明确写出这个缺陷 —— 不假装做过分组切分。
  2) 标准化只统计**训练集**；推理端从 norm_stats.json 读回同一份。
  3) 标签顺序只由 labels.json 决定，训练与推理都读它。
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import dataset  # noqa: E402
import features  # noqa: E402
import seals  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = PROJECT_ROOT / "models"

SEED = 42
DIM63 = features.DIM
DIM128 = features.PAIR_DIM

# 增广参数（DESIGN.md §2.7）
AUG_JITTER = 0.01          # 高斯抖动 σ（单位化尺度）
AUG_ROT_DEG = 12.0         # 绕掌心法向的小角度旋转
AUG_SCALE = (0.92, 1.08)   # 尺度扰动
AUG_DROP_RATE = 0.10       # 随机丢弃 10% 原始训练帧（时间抖动）


# ================================================================ 数据
def load_rows(root: Path) -> tuple[list[np.ndarray], list[np.ndarray | None], list[str], list[dict]]:
    """读全部会话 -> 原始 21 点（主手 / 副手）、标签、行元信息。

    返回的坐标是**原始值**，归一化在 build_features 里统一做（单一真源）。
    """
    sessions = dataset.load_all(root)
    if not sessions:
        raise SystemExit(f"[train] ✗ {root} 下没有可用会话（samples.csv）")

    pts1: list[np.ndarray] = []
    pts2: list[np.ndarray | None] = []
    labels: list[str] = []
    meta: list[dict] = []

    for s in sessions:
        for row in s["rows"]:
            label = row.get("label", "")
            if label not in seals.ALL_IDS:
                continue
            p1 = dataset.points_of(row)
            p2 = None
            # 第二只手的列以 x2_0 开头；缺失时是空字符串
            if row.get("x2_0"):
                try:
                    p2 = np.array([[float(row[f"x2_{i}"]), float(row[f"y2_{i}"]),
                                    float(row[f"z2_{i}"])] for i in range(features.N_POINTS)],
                                  dtype=np.float32)
                except (KeyError, ValueError):
                    p2 = None
            pts1.append(p1)
            pts2.append(p2)
            labels.append(label)
            meta.append({
                "session_id": row.get("session_id", s["session_id"]),
                "frame_id": int(float(row.get("frame_id") or 0)),
                "bg_tag": row.get("bg_tag", "unknown"),
                "dist_tag": row.get("dist_tag", "unknown"),
                "hand_count": int(float(row.get("hand_count") or 1)),
            })
    return pts1, pts2, labels, meta


def build_features(pts1, pts2, dim: int) -> np.ndarray:
    """按目标维度生成归一化特征（63 或 128）。"""
    if dim == DIM63:
        return np.stack([features.normalize_from_points(p) for p in pts1]).astype(np.float32)
    if dim == DIM128:
        return np.stack([features.normalize_pair(p, q) for p, q in zip(pts1, pts2)]).astype(np.float32)
    raise ValueError(f"不支持的维度 {dim}")


def class_order(labels: list[str]) -> list[str]:
    """类别顺序 = seals.ALL_IDS 中实际出现的那些（labels.json 的唯一来源）。"""
    present = set(labels)
    ordered = [sid for sid in seals.ALL_IDS if sid in present]
    missing = [sid for sid in seals.ALL_IDS if sid not in present]
    if missing:
        print(f"[train] ⚠ 数据里没有这些类别，本次不训练：{', '.join(missing)}")
    return ordered


# ================================================================ 划分
def split_indices(labels: list[str], meta: list[dict], seed: int,
                  val_frac: float, test_frac: float) -> tuple[list[int], list[int], list[int], dict]:
    """返回 train/val/test 下标与切分说明。

    优先「按会话分组」：每类里取最后 2 个会话分别做 test / val。
    某类会话数 < 3 时无法分组（整类会掉出训练集），退化为逐类分层切分。
    """
    by_label_sessions: dict[str, list[str]] = defaultdict(list)
    for lab, m in zip(labels, meta):
        sid = m["session_id"]
        if sid not in by_label_sessions[lab]:
            by_label_sessions[lab].append(sid)

    min_sessions = min(len(v) for v in by_label_sessions.values())
    rng = random.Random(seed)
    train: list[int] = []
    val: list[int] = []
    test: list[int] = []

    if min_sessions >= 3:
        strategy = "session_grouped"
        split_sessions = {"train": [], "val": [], "test": []}
        session_to_group: dict[str, str] = {}
        for lab, sids in by_label_sessions.items():
            sids = sorted(sids)
            session_to_group[sids[-1]] = "test"
            session_to_group[sids[-2]] = "val"
            for sid in sids[:-2]:
                session_to_group[sid] = "train"
        for i, m in enumerate(meta):
            g = session_to_group.get(m["session_id"], "train")
            {"train": train, "val": val, "test": test}[g].append(i)
        for sid, g in session_to_group.items():
            split_sessions[g].append(sid)
        note = ("按会话分组切分：每类最后两个会话分别做 test/val，其余 train。"
                "同一会话的帧不会跨 split。")
    else:
        strategy = "per_class_stratified"
        split_sessions = {"train": [], "val": [], "test": []}
        by_label: dict[str, list[int]] = defaultdict(list)
        for i, lab in enumerate(labels):
            by_label[lab].append(i)
        for lab, idxs in by_label.items():
            idxs = idxs[:]
            rng.shuffle(idxs)
            n = len(idxs)
            n_test = max(1, int(round(n * test_frac)))
            n_val = max(1, int(round(n * val_frac)))
            test.extend(idxs[:n_test])
            val.extend(idxs[n_test:n_test + n_val])
            train.extend(idxs[n_test + n_val:])
        note = ("数据里每类只有 1 个会话，无法做「按会话分组」，"
                "退化为逐类分层（frame-level）切分。"
                "同一会话的相邻帧高度相关，这个测试精度偏乐观，"
                "只能当工程冒烟值，不能当对外口径。")

    info = {
        "strategy": strategy,
        "note": note,
        "seed": seed,
        "val_frac": val_frac,
        "test_frac": test_frac,
        "sessions_per_class": {k: len(v) for k, v in by_label_sessions.items()},
        "split_sessions": split_sessions,
        "n_train_frames": len(train),
        "n_val_frames": len(val),
        "n_test_frames": len(test),
    }
    return train, val, test, info


# ================================================================ 增广
def _rot_matrix(deg: float) -> np.ndarray:
    r = np.deg2rad(deg)
    c, s = np.cos(r), np.sin(r)
    m = np.eye(3, dtype=np.float32)
    m[0, 0], m[0, 1] = c, -s
    m[1, 0], m[1, 1] = s, c
    return m


def augment(vec: np.ndarray, dim: int, n_copies: int, rng: np.random.Generator) -> list[np.ndarray]:
    """在归一化特征空间做增广（旋转 / 尺度 / 抖动）。

    63 维：整体旋转 + 缩放 + 抖动。
    128 维：主手与副手块**用同一个旋转与尺度**（副手本来就在主手坐标系里），
            两块各自加独立抖动；两个元信息位保持不变。
    """
    out: list[np.ndarray] = []
    for _ in range(n_copies):
        deg = rng.uniform(-AUG_ROT_DEG, AUG_ROT_DEG)
        scale = rng.uniform(*AUG_SCALE)
        rot = _rot_matrix(deg) * scale

        v = vec.copy()
        if dim == DIM63:
            block = v.reshape(features.N_POINTS, 3) @ rot.T
            block += rng.normal(0.0, AUG_JITTER, block.shape).astype(np.float32)
            out.append(block.reshape(-1).astype(np.float32))
        else:
            a = v[0:DIM63].reshape(features.N_POINTS, 3) @ rot.T
            a += rng.normal(0.0, AUG_JITTER, a.shape).astype(np.float32)
            v[0:DIM63] = a.reshape(-1)
            if v[DIM63 * 2] > 0:          # 有副手才增广副手块
                b = v[DIM63:DIM63 * 2].reshape(features.N_POINTS, 3) @ rot.T
                b += rng.normal(0.0, AUG_JITTER, b.shape).astype(np.float32)
                v[DIM63:DIM63 * 2] = b.reshape(-1)
            out.append(v)
    return out


def make_train_set(X: np.ndarray, y: np.ndarray, idx: list[int], dim: int,
                   copies: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """原始训练帧（可选丢 10%）+ n 份增广。"""
    keep = [i for i in idx if rng.random() >= AUG_DROP_RATE]
    xs = [X[i] for i in keep]
    ys = [int(y[i]) for i in keep]
    for i in keep:
        for a in augment(X[i], dim, copies, rng):
            xs.append(a)
            ys.append(int(y[i]))
    return np.stack(xs).astype(np.float32), np.asarray(ys, dtype=np.int64)


# ================================================================ 评估
def evaluate(y_true, y_pred, classes: list[str]) -> dict:
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

    labels = list(range(len(classes)))
    p, r, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "per_class": {
            c: {"precision": float(p[i]), "recall": float(r[i]),
                "f1": float(f1[i]), "support": int(support[i])}
            for i, c in enumerate(classes)
        },
        "confusion_matrix": cm.tolist(),
    }


def hand_count_shortcut(X128: np.ndarray, y: np.ndarray, idx_train, idx_test) -> float:
    """只用「有没有第二只手」这一位做分类，测试集能得多少分。

    用途：诊断 128 维模型是不是在抄近路。如果这个数字很高，说明类别与手数
    强相关（本次数据里申/寅几乎都是单手，其余多为双手），128 维模型的精度
    有一部分来自 `has_second` 标记而不是手型 —— 报告里必须说清楚。
    """
    from collections import Counter

    has2 = X128[:, DIM63 * 2] > 0.5
    mapping: dict[bool, int] = {}
    for flag in (True, False):
        labs = [int(y[i]) for i in idx_train if bool(has2[i]) == flag]
        mapping[flag] = Counter(labs).most_common(1)[0][0] if labs else 0
    pred = np.asarray([mapping[bool(has2[i])] for i in idx_test])
    return float((pred == y[idx_test]).mean())


def plot_confusion(cm: np.ndarray, classes: list[str], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.2, 6.2), dpi=150)
    im = ax.imshow(cm, cmap="Reds")
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(classes)), classes, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Seal classifier confusion matrix (test)")
    thresh = cm.max() / 2 if cm.max() else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j]:
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=7,
                        color="white" if cm[i, j] > thresh else "#333")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ================================================================ 模型
def tf_status() -> tuple[bool, str]:
    """TensorFlow 是否真的能导入。

    注意：只看 `find_spec` 不够 —— 本机 Smart App Control 会拦下
    `_pywrap_tf_session.pyd`，包在、但 import 抛 DLL load failed。
    这时必须转 scikit-learn 路线（DESIGN.md §3.1 的备选方案）。
    """
    try:
        import tensorflow as tf

        return True, tf.__version__
    except Exception as exc:   # ImportError / OSError 都可能
        first = str(exc).splitlines()[0] if str(exc) else ""
        return False, f"{type(exc).__name__}: {first[:160]}"


def build_mlp(dim: int, n_classes: int):
    import tensorflow as tf

    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(dim,)),
        tf.keras.layers.Dense(128, use_bias=False),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Activation("relu"),
        tf.keras.layers.Dropout(0.30),
        tf.keras.layers.Dense(64, use_bias=False),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Activation("relu"),
        tf.keras.layers.Dropout(0.20),
        tf.keras.layers.Dense(n_classes, activation="softmax"),
    ], name=f"seal_mlp_{dim}")


def train_one(dim: int, X: np.ndarray, y: np.ndarray, idx_train, idx_val,
              classes: list[str], epochs: int, batch: int, seed: int):
    """训练一个维度对应的 MLP，返回 (model, scaler-ish stats, history, val_pred)。"""
    import tensorflow as tf
    from sklearn.utils.class_weight import compute_class_weight

    tf.keras.utils.set_random_seed(seed)

    # —— 标准化：只用训练集统计（严禁用全量数据算）
    Xtr_raw = X[idx_train]
    mean = Xtr_raw.mean(axis=0).astype(np.float32)
    std = Xtr_raw.std(axis=0).astype(np.float32)
    std = np.where(std < 1e-6, 1e-6, std).astype(np.float32)

    rng = np.random.default_rng(seed)
    Xtr, ytr = make_train_set(X, y, idx_train, dim, copies=3, rng=rng)
    Xtr = (Xtr - mean) / std
    Xva = ((X[idx_val] - mean) / std).astype(np.float32)
    yva = y[idx_val]

    present = np.unique(ytr)
    weights = compute_class_weight("balanced", classes=present, y=ytr)
    class_weight = {int(c): float(w) for c, w in zip(present, weights)}

    model = build_mlp(dim, len(classes))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    callbacks = [
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                             patience=8, min_lr=1e-5, verbose=0),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=20,
                                         restore_best_weights=True, verbose=0),
    ]
    t0 = time.time()
    hist = model.fit(Xtr, ytr, validation_data=(Xva, yva),
                     epochs=epochs, batch_size=batch, class_weight=class_weight,
                     callbacks=callbacks, verbose=2)
    train_sec = time.time() - t0

    val_prob = model.predict(Xva, verbose=0)
    val_pred = val_prob.argmax(axis=1)
    return {
        "model": model,
        "mean": mean,
        "std": std,
        "history": {k: [float(v) for v in vals] for k, vals in hist.history.items()},
        "train_seconds": round(train_sec, 1),
        "n_train_augmented": int(len(ytr)),
        "val_pred": val_pred,
        "val_true": yva,
    }


def train_one_sklearn(dim: int, X: np.ndarray, y: np.ndarray, idx_train, idx_val,
                      epochs: int, batch: int, seed: int):
    """scikit-learn 版主力模型（TF 被系统策略拦截时的等价路线）。

    网络结构与 DESIGN.md §3.2 一致（128 → 64 → num_classes），只是没有
    BatchNorm/Dropout（sklearn 的 MLP 不支持），用 L2 正则（alpha）替代。
    导出为 .npz 权重，推理端纯 numpy 前向 —— 不依赖任何受策略限制的二进制。
    """
    from sklearn.neural_network import MLPClassifier

    Xtr_raw = X[idx_train]
    mean = Xtr_raw.mean(axis=0).astype(np.float32)
    std = Xtr_raw.std(axis=0).astype(np.float32)
    std = np.where(std < 1e-6, 1e-6, std).astype(np.float32)

    rng = np.random.default_rng(seed)
    Xtr, ytr = make_train_set(X, y, idx_train, dim, copies=3, rng=rng)
    Xtr = (Xtr - mean) / std
    Xva = ((X[idx_val] - mean) / std).astype(np.float32)
    yva = y[idx_val]

    model = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        solver="adam",
        alpha=1e-4,                 # 轻量 L2，抑制过拟合
        batch_size=batch,
        learning_rate_init=1e-3,
        max_iter=epochs,
        n_iter_no_change=25,
        tol=1e-4,
        random_state=seed,
    )
    t0 = time.time()
    model.fit(Xtr, ytr)
    train_sec = time.time() - t0

    val_pred = model.predict(Xva)
    history = {"loss": [float(v) for v in getattr(model, "loss_curve_", [])]}
    return {
        "model": model,
        "mean": mean,
        "std": std,
        "history": history,
        "train_seconds": round(train_sec, 1),
        "n_train_augmented": int(len(ytr)),
        "val_pred": np.asarray(val_pred),
        "val_true": yva,
        "epochs_ran": int(getattr(model, "n_iter_", len(history["loss"]))),
    }


def export_numpy_mlp(model, mean: np.ndarray, std: np.ndarray, path: Path) -> None:
    """把 sklearn MLP 的权重导出成 .npz（推理端 features 的纯 numpy 前向）。"""
    if not getattr(model, "coefs_", None):
        raise RuntimeError("模型还没训练好（coefs_ 为空）")
    weights = {}
    for i, (w, b) in enumerate(zip(model.coefs_, model.intercepts_), start=1):
        weights[f"W{i}"] = np.asarray(w, dtype=np.float32)
        weights[f"b{i}"] = np.asarray(b, dtype=np.float32)
    weights["mean"] = np.asarray(mean, dtype=np.float32)
    weights["std"] = np.asarray(std, dtype=np.float32)
    np.savez_compressed(path, **weights)


def export_tflite(model, path: Path) -> bytes:
    import tempfile

    import tensorflow as tf

    converter = None
    try:
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
    except Exception as exc:      # Keras 3 的部分版本对 from_keras_model 支持不完整
        print(f"[train]   直接转换失败（{type(exc).__name__}），改用 SavedModel 中转")
        tmp = Path(tempfile.mkdtemp(prefix="seal_export_"))
        model.export(str(tmp))
        converter = tf.lite.TFLiteConverter.from_saved_model(str(tmp))
    converter.optimizations = [tf.lite.Optimize.DEFAULT]   # 权重量化（动态范围）
    data = converter.convert()
    path.write_bytes(data)
    return data


def tflite_predict(path: Path, X: np.ndarray) -> np.ndarray:
    import tensorflow as tf

    interp = tf.lite.Interpreter(model_path=str(path))
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    preds = []
    for row in X.astype(np.float32):
        interp.set_tensor(inp["index"], row.reshape(1, -1))
        interp.invoke()
        preds.append(int(np.argmax(interp.get_tensor(out["index"]))))
    return np.asarray(preds)


# ================================================================ 主流程
def main(argv=None) -> int:
    import console

    console.setup()          # Windows 控制台是 GBK，emoji 会直接抛 UnicodeEncodeError
    ap = argparse.ArgumentParser(description="结印分类器训练")
    ap.add_argument("--data", type=Path, default=dataset.DATA_RAW)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--features", choices=["auto", "63", "128"], default="auto",
                    help="auto = 两种都训练，按验证集挑选")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--backend", choices=["auto", "tf", "sklearn"], default="auto",
                    help="auto = 能用 TensorFlow 就用，被系统策略拦截则自动降级 sklearn")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args(argv)

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    random.seed(args.seed)
    np.random.seed(args.seed)

    # ---------- 选后端 ----------
    tf_ok, tf_info = tf_status()
    if args.backend == "tf" and not tf_ok:
        raise SystemExit(f"[train] ✗ 指定了 --backend tf，但 TensorFlow 不可用：{tf_info}")
    backend = "tf" if (args.backend in ("auto", "tf") and tf_ok) else "sklearn"
    if backend == "tf":
        print(f"[train] 后端: TensorFlow {tf_info}")
    else:
        reason = "按参数指定" if args.backend == "sklearn" else f"TensorFlow 不可用（{tf_info}）"
        print(f"[train] 后端: scikit-learn MLP —— {reason}")
        print("[train]   推理产物为 .npz 权重，用纯 numpy 前向，不依赖任何受策略限制的二进制")

    t_start = time.time()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    # ---------- 读数据 ----------
    pts1, pts2, labels, meta = load_rows(args.data)
    classes = class_order(labels)
    if len(classes) < 2:
        raise SystemExit("[train] ✗ 至少需要 2 个类别才能训练")
    class_to_idx = {c: i for i, c in enumerate(classes)}
    y = np.asarray([class_to_idx[l] for l in labels], dtype=np.int64)

    n_with_second = sum(1 for p in pts2 if p is not None)
    print(f"[train] 帧数 {len(y)} · 类别 {len(classes)} · 会话 "
          f"{len({m['session_id'] for m in meta})} · 双手帧 {n_with_second} "
          f"({100 * n_with_second / len(y):.1f}%)")

    idx_train, idx_val, idx_test, split_info = split_indices(
        labels, meta, args.seed, args.val, args.test)
    print(f"[train] 切分: {split_info['strategy']} "
          f"train/val/test = {len(idx_train)}/{len(idx_val)}/{len(idx_test)} 帧")
    print(f"[train] 提示: {split_info['note']}")

    # ---------- 候选特征维度 ----------
    dims = [DIM63, DIM128] if args.features == "auto" else [int(args.features)]
    candidates: dict[str, dict] = {}
    trained: dict[str, dict] = {}

    for dim in dims:
        print(f"\n[train] ===== 特征 {dim} 维 =====")
        X = build_features(pts1, pts2, dim)
        if backend == "tf":
            res = train_one(dim, X, y, idx_train, idx_val, classes,
                            args.epochs, args.batch, args.seed)
            n_params = int(res["model"].count_params())
        else:
            res = train_one_sklearn(dim, X, y, idx_train, idx_val,
                                    args.epochs, args.batch, args.seed)
            n_params = int(sum(w.size for w in res["model"].coefs_)
                           + sum(b.size for b in res["model"].intercepts_))
        val_metrics = evaluate(res["val_true"].tolist(), res["val_pred"].tolist(), classes)
        candidates[str(dim)] = {
            "feature_dim": dim,
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "train_seconds": res["train_seconds"],
            "n_train_augmented": res["n_train_augmented"],
            "epochs_ran": int(res.get("epochs_ran", len(res["history"].get("loss", [])))),
            "params": n_params,
        }
        trained[str(dim)] = res
        print(f"[train] {dim} 维 验证: acc={val_metrics['accuracy']:.4f} "
              f"macro-F1={val_metrics['macro_f1']:.4f} "
              f"({res['train_seconds']} s, {candidates[str(dim)]['epochs_ran']} epochs)")

    # ---------- 选模型（按验证集，禁止看测试集） ----------
    best_key = max(candidates, key=lambda k: (candidates[k]["val_macro_f1"],
                                              candidates[k]["val_accuracy"]))
    best = trained[best_key]
    best_dim = int(best_key)
    print(f"\n[train] 选中 {best_dim} 维模型（按验证集 macro-F1）")

    X_best = build_features(pts1, pts2, best_dim)
    Xte = ((X_best[idx_test] - best["mean"]) / best["std"]).astype(np.float32)
    yte = y[idx_test]

    # ---------- 测试集评估 ----------
    if backend == "tf":
        prob = best["model"].predict(Xte, verbose=0)
    else:
        prob = best["model"].predict_proba(Xte)
    pred = np.asarray(prob).argmax(axis=1)
    test_metrics = evaluate(yte.tolist(), pred.tolist(), classes)
    print(f"[train] 测试集: acc={test_metrics['accuracy']:.4f} "
          f"macro-F1={test_metrics['macro_f1']:.4f}")

    # 防捷径诊断：类别是否会光靠「检测到几只手」就分开了
    X128_all = build_features(pts1, pts2, DIM128)
    shortcut_acc = hand_count_shortcut(X128_all, y, idx_train, idx_test)
    print(f"[train] 只看「有没有第二只手」的测试准确率 {shortcut_acc:.4f} "
          f"（越接近真实精度，说明模型越可能靠手数抄近路）")

    # ---------- 基线 A：逻辑回归（63 维，验证特征是否可分） ----------
    baseline = {}
    try:
        from sklearn.linear_model import LogisticRegression

        X63 = build_features(pts1, pts2, DIM63)
        mean63 = X63[idx_train].mean(axis=0)
        std63 = np.where(X63[idx_train].std(axis=0) < 1e-6, 1e-6, X63[idx_train].std(axis=0))
        clf = LogisticRegression(max_iter=3000, random_state=args.seed)
        clf.fit((X63[idx_train] - mean63) / std63, y[idx_train])
        base_pred = clf.predict((X63[idx_test] - mean63) / std63)
        bm = evaluate(yte.tolist(), base_pred.tolist(), classes)
        baseline = {"model": "LogisticRegression(63)", "accuracy": bm["accuracy"],
                    "macro_f1": bm["macro_f1"]}
        print(f"[train] 基线 逻辑回归 63 维: acc={bm['accuracy']:.4f} "
              f"macro-F1={bm['macro_f1']:.4f}")
    except Exception as exc:      # 基线失败不该阻断主流程
        baseline = {"model": "LogisticRegression(63)", "error": f"{type(exc).__name__}: {exc}"}

    # ---------- 导出 ----------
    trained_at = datetime.now().isoformat(timespec="seconds")
    artifacts: dict[str, str] = {}
    consistency: float | None = None

    if backend == "tf":
        keras_path = out / "seal_mlp.keras"
        tflite_path = out / "seal_mlp.tflite"
        best["model"].save(keras_path)
        export_tflite(best["model"], tflite_path)
        print(f"[train] 已导出 {keras_path.name} "
              f"({keras_path.stat().st_size / 1024:.0f} KB) / "
              f"{tflite_path.name} ({tflite_path.stat().st_size / 1024:.0f} KB)")
        # TFLite 与 Keras 的一致性冒烟测试（量化后是否掉点）
        tfl_pred = tflite_predict(tflite_path, Xte[: min(200, len(Xte))])
        consistency = float((tfl_pred == yte[: len(tfl_pred)]).mean())
        print(f"[train] TFLite 前 {len(tfl_pred)} 条测试样本准确率 {consistency:.4f}"
              f"（应与 Keras 接近）")
        artifacts.update({"keras": keras_path.name, "tflite": tflite_path.name})
    else:
        from mlp_numpy import NumpyMLP

        npz_path = out / "seal_mlp.npz"
        export_numpy_mlp(best["model"], best["mean"], best["std"], npz_path)
        print(f"[train] 已导出 {npz_path.name} ({npz_path.stat().st_size / 1024:.0f} KB)")
        # 自检：纯 numpy 前向必须与 sklearn 的预测逐条一致。
        # 注意这里要喂**未标准化**的特征（npz 内部自带 mean/std），
        # 喂已经标准化过的 Xte 会二次标准化 —— 曾经因此误判成「前向不等价」。
        np_pred = NumpyMLP(npz_path).predict(X_best[idx_test])
        consistency = float((np_pred == pred).mean())
        print(f"[train] numpy 前向与 sklearn 预测一致率 {consistency:.4f}")
        artifacts["npz"] = npz_path.name

    labels_payload = {
        "classes": classes,
        "num_classes": len(classes),
        "trained_at": trained_at,
        "feature_dim": best_dim,
        "backend": backend,
        "notes": "类别顺序唯一真源；推理端必须按此顺序解释模型输出",
    }
    (out / "labels.json").write_text(
        json.dumps(labels_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    norm_payload = {
        "version": "v1",
        "feature_dim": best_dim,
        "mean": [float(v) for v in best["mean"]],
        "std": [float(v) for v in best["std"]],
        "eps": float(features.EPS),
        "trained_at": trained_at,
    }
    (out / "norm_stats.json").write_text(
        json.dumps(norm_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    (out / "history.json").write_text(
        json.dumps(best["history"], ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "splits.json").write_text(
        json.dumps(split_info, ensure_ascii=False, indent=2), encoding="utf-8")

    # 坏例：测试集里预测错的 5 条，便于回头看是哪几帧
    wrong = np.where(pred != yte)[0][:5]
    bad_cases = [{
        "session_id": meta[idx_test[i]]["session_id"],
        "frame_id": meta[idx_test[i]]["frame_id"],
        "true": classes[int(yte[i])],
        "pred": classes[int(pred[i])],
        "prob": float(prob[i][pred[i]]),
    } for i in wrong]

    caveats: list[str] = []
    if split_info["strategy"] != "session_grouped":
        caveats.append("每类只有 1 个会话：切分只能逐类分层，同一会话相邻帧高度相关，"
                       "测试精度偏乐观；补采到每类 ≥3 会话后重训才算对外口径。")
    if len({m["bg_tag"] for m in meta}) < 2:
        caveats.append("只有一种背景/光照条件（desk_day），无法给出跨条件精度。")
    if n_with_second < len(y) * 0.9 and best_dim == DIM128:
        caveats.append("双手帧占比不足，128 维里的副手块有大量零填充，可能引入噪声。")
    if shortcut_acc >= 0.5:
        caveats.append(
            f"类别与手数强相关：只看「有没有第二只手」就能拿到 {shortcut_acc * 100:.0f}% "
            "测试准确率。128 维模型的精度可能有一部分来自 has_second 标记而不是手型；"
            "补采时请让每个印尽量保持同样的手数（或统一单手），否则实机换姿势会掉点。")
    if backend == "sklearn":
        caveats.append(
            "本机 Smart App Control 拦截了 TensorFlow 的二进制（_pywrap_tf_session.pyd），"
            "本次用 scikit-learn MLP 训练，产物为 seal_mlp.npz + 纯 numpy 前向；"
            "换到不受策略限制的机器可用 `--backend tf` 重训，得到同结构的 TFLite。")

    metrics = {
        "trained_at": trained_at,
        "seed": args.seed,
        "backend": backend,
        "artifacts": artifacts,
        "feature_dim": best_dim,
        "model": ("MLP-128-64 (tensorflow/keras)" if backend == "tf"
                  else "MLP-128-64 (scikit-learn, numpy 推理)")
        + f" · {best_dim}-dim input",
        "params": candidates[str(best_dim)]["params"],
        "classes": classes,
        "n_frames": int(len(y)),
        "n_train_frames": len(idx_train),
        "n_val_frames": len(idx_val),
        "n_test_frames": len(idx_test),
        "n_train_augmented": candidates[str(best_dim)]["n_train_augmented"],
        "split": {k: split_info[k] for k in
                  ("strategy", "note", "sessions_per_class", "split_sessions")},
        "test": test_metrics,
        "val": {"accuracy": candidates[str(best_dim)]["val_accuracy"],
                "macro_f1": candidates[str(best_dim)]["val_macro_f1"]},
        "baseline": baseline,
        "candidates": candidates,
        "export_consistency_accuracy": consistency,
        "hand_count_only_accuracy": shortcut_acc,
        "cross_condition": None,
        "cross_condition_note": ("没有留出的第二套背景/光照条件，"
                                 "本轮无法计算跨条件精度"),
        "bad_cases": bad_cases,
        "caveats": caveats,
        "duration_sec": round(time.time() - t_start, 1),
    }
    (out / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    if not args.no_plot:
        try:
            plot_confusion(np.asarray(test_metrics["confusion_matrix"]), classes,
                           out / "confusion.png")
            print(f"[train] 已生成 {(out / 'confusion.png').name}")
        except Exception as exc:
            print(f"[train] ⚠ 混淆矩阵图生成失败：{exc}")

    # ---------- 报告 ----------
    print("\n" + "=" * 62)
    print("训练报告")
    print("=" * 62)
    print(f"  后端        {backend}")
    print(f"  模型        {best_dim} 维 MLP，参数量 {candidates[str(best_dim)]['params']}")
    print(f"  切分        {split_info['strategy']}")
    print(f"  产物        {', '.join(artifacts.values()) or '—'}")
    print(f"  测试集      acc {test_metrics['accuracy'] * 100:.1f}% · "
          f"macro-F1 {test_metrics['macro_f1']:.3f}")
    if "accuracy" in baseline:
        print(f"  基线        逻辑回归 acc {baseline['accuracy'] * 100:.1f}% · "
              f"macro-F1 {baseline['macro_f1']:.3f}")
    print(f"  逐类召回    " + "  ".join(
        f"{seals.cn(c)} {test_metrics['per_class'][c]['recall'] * 100:.0f}%"
        for c in classes))
    print(f"  产物目录    {out}")
    if caveats:
        print("  ⚠ 诚实说明")
        for c in caveats:
            print(f"    · {c}")
    print("=" * 62)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
