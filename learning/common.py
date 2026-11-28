# -*- coding: utf-8 -*-
"""learning/common.py —— 自学习闭环的公共工具（纯 stdlib + numpy）。"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ["LEARNING_DATA"]) if os.environ.get("LEARNING_DATA") else ROOT / "data"
POOL = DATA / "online_pool"
TRAIN_POOL = DATA / "train_pool"
TO_LABEL = DATA / "to_label"
MODELS = DATA / "models"
REJECTED = DATA / "rejected"
DAILY = DATA / "daily_report"
NIGHTLY = DATA / "nightly"

CFG = {
    "capacity": 50_000,          # 在线池容量上限（窗）
    "conf_auto": 0.95,           # 自动标注置信阈值
    "conf_low": 0.50,            # 低于此值进待标注队列
    "votes_auto": 3,             # 三票一致
    "drift_conf_drop": 0.15,     # 平均置信下降 >15%
    "drift_reject_rate": 0.40,   # 拒识率 >40%
    "drift_maha_sigmas": 6.0,    # 无 p99 时的兜底阈值（单位：马氏距离）
    "human_weight": 1.0,
    "auto_weight": 0.5,
    "promote_f1_gain": 0.01,     # 准入：macro-F1 至少 +1.0 个点
    "keep_versions": 3,
    "nightly_phases": ["load", "split", "train", "evaluate", "save"],
}


def ensure_dirs():
    for d in (DATA, POOL, TRAIN_POOL, TO_LABEL, MODELS, REJECTED, DAILY, NIGHTLY):
        d.mkdir(parents=True, exist_ok=True)


def now_ts() -> float:
    return time.time()


def today() -> str:
    return time.strftime("%Y-%m-%d")


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha1(*parts) -> str:
    h = hashlib.sha1()
    for p in parts:
        if isinstance(p, np.ndarray):
            h.update(np.ascontiguousarray(p, dtype=np.float32).tobytes())
        else:
            h.update(str(p).encode("utf-8"))
    return h.hexdigest()


def read_json(path: Path, default=None):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def load_npz(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def save_npz(path: Path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)


def pool_files() -> list[Path]:
    return sorted(POOL.glob("*.npz"))


def load_pool(days: int | None = None) -> dict:
    """合并加载在线池；days=None 表示全部。"""
    files = pool_files()
    if days:
        files = files[-days:]
    if not files:
        return {}
    keys = ["emb", "pred", "conf", "ts", "room", "model_version", "votes",
            "abstain", "seg_id", "sample_hash"]
    acc = {k: [] for k in keys}
    for f in files:
        d = load_npz(f)
        for k in keys:
            if k in d:
                acc[k].append(d[k])
    out = {}
    for k in keys:
        if not acc[k]:
            continue
        if k == "emb":
            out[k] = np.concatenate(acc[k], axis=0).astype(np.float32)
        elif k in ("pred", "votes"):
            out[k] = np.concatenate(acc[k]).astype(np.int64)
        elif k in ("conf", "ts"):
            out[k] = np.concatenate(acc[k]).astype(np.float64)
        elif k == "abstain":
            out[k] = np.concatenate(acc[k]).astype(bool)
        else:
            out[k] = np.concatenate([np.asarray(x, dtype=str) for x in acc[k]]).astype(str)
    return out


def append_rows(path: Path, rows: dict):
    old = load_npz(path) if path.exists() else {}
    merged = {}
    all_keys = set(old) | set(rows)
    for k in all_keys:
        a = old.get(k)
        b = rows.get(k)
        if a is None:
            merged[k] = b
        elif b is None:
            merged[k] = a
        else:
            merged[k] = np.concatenate([a, b], axis=0)
    save_npz(path, **merged)


def group_split(seg_ids: np.ndarray, test_ratio: float = 0.2, seed: int = 0):
    """按段分组切分：同一 seg_id 只出现在一侧。"""
    uniq = sorted(set(str(s) for s in seg_ids))
    if not uniq:
        return np.zeros(0, bool), np.zeros(0, bool)
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(uniq))
    n_test = max(1, int(round(len(uniq) * test_ratio)))
    test_segs = set(uniq[i] for i in idx[:n_test])
    is_test = np.array([str(s) in test_segs for s in seg_ids])
    return ~is_test, is_test


def leak_check(train_mask, test_mask, seg_ids) -> dict:
    a = set(np.asarray(seg_ids)[train_mask].tolist())
    b = set(np.asarray(seg_ids)[test_mask].tolist())
    overlap = sorted(a & b)
    return {"pass": len(overlap) == 0, "overlap": overlap[:10],
            "n_train_segments": len(a), "n_test_segments": len(b)}


def macro_f1(y, p, n_classes: int) -> float:
    fs = []
    for c in range(n_classes):
        tp = int(((p == c) & (y == c)).sum())
        fp = int(((p == c) & (y != c)).sum())
        fn = int(((p != c) & (y == c)).sum())
        if tp + fp + fn == 0:
            continue
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        fs.append(0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec))
    return float(np.mean(fs)) if fs else 0.0


def false_positive_rate(y, p, positive: int) -> float:
    neg = y != positive
    if neg.sum() == 0:
        return 0.0
    return float(((p == positive) & neg).sum() / neg.sum())
