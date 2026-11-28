# -*- coding: utf-8 -*-
"""把四个公开/自采语料统一切窗并缓存为 npz。

缓存字段
--------
X        : float16 [N, 200, 64]  幅度（未归一化；训练时做功率归一化）
y        : int8    [N]           统一本体索引
seg      : int32   [N]           录制段 id（同段窗口必须同属 train/test）
seg_names: <U...   [S]           段名
domain   : int16   [N]           数据集内域 id（房间/位置/天/环境）
subject  : int16   [N]           受试者 id（未知为 0）
dataset_id: int8                  数据集 id（见 ontology.DATASETS）
k_real   : int16                  有效子载波数（其余为零填充）
qc       : int8    [N]           0 pass / 1 warn / 2 fail（仅 P03 有真实值）

用法：python -m omni_csi.build_cache
"""

from __future__ import annotations

import glob
import json
import os
import sys
import time
from collections import Counter

import numpy as np

ROOT = r"F:\newwork"
TOOLS = os.path.join(ROOT, "csi_firmware", "tools")
CACHE = os.path.join(ROOT, "omni_csi", "cache")
sys.path.insert(0, TOOLS)

from csi_io import load_csi_csv  # noqa: E402
from omni_csi.ontology import C2I, DATASETS  # noqa: E402

WIN = 200
N_SUB = 64


def windows(amp: np.ndarray, stride: int = 100, win: int = WIN) -> np.ndarray | None:
    if len(amp) < win:
        return None
    starts = list(range(0, len(amp) - win + 1, stride))
    if not starts:
        return None
    return np.stack([amp[s:s + win] for s in starts]).astype(np.float16)


def pad_sub(a: np.ndarray, n: int = N_SUB) -> np.ndarray:
    if a.shape[-1] >= n:
        return a[..., :n]
    return np.concatenate(
        [a, np.zeros(a.shape[:-1] + (n - a.shape[-1],), dtype=a.dtype)], axis=-1)


def save(name: str, X, y, seg, seg_names, domain, subject, dataset_id, k_real, qc=None):
    os.makedirs(CACHE, exist_ok=True)
    if qc is None:
        qc = np.zeros(len(y), np.int8)
    path = os.path.join(CACHE, f"{name}.npz")
    np.savez(
        path,
        X=np.asarray(X, np.float16),
        y=np.asarray(y, np.int8),
        seg=np.asarray(seg, np.int32),
        seg_names=np.asarray(seg_names),
        domain=np.asarray(domain, np.int16),
        subject=np.asarray(subject, np.int16),
        dataset_id=np.asarray(dataset_id, np.int8),
        k_real=np.asarray(k_real, np.int16),
        qc=np.asarray(qc, np.int8),
    )
    print(f"  -> {path}  X={np.asarray(X).shape}  segs={len(set(seg_names))}  classes={Counter(np.asarray(y).tolist())}")


def build_sw():
    print("[SW-CSI]")
    raw = os.path.join(TOOLS, "raw")
    X, y, seg, names, dom, subj = [], [], [], [], [], []
    seg_names = []
    for sess, d in (("p1", 0), ("p2", 1)):
        for f in sorted(glob.glob(os.path.join(raw, f"{sess}_*.csv"))):
            base = os.path.basename(f)[:-4]
            parts = base.split("_")
            if len(parts) < 3 or parts[1] not in C2I:
                continue
            try:
                _, _, amp, _ = load_csi_csv(f)
            except Exception as e:
                print("  skip", base, e)
                continue
            amp = amp[::2]                      # 200 Hz -> 100 Hz
            w = windows(amp, stride=100)
            if w is None:
                continue
            w = pad_sub(w)
            sid = len(seg_names)
            seg_names.append(base)
            X.append(w)
            y.extend([C2I[parts[1]]] * len(w))
            seg.extend([sid] * len(w))
            dom.extend([d] * len(w))
            subj.extend([0] * len(w))
    save("sw", np.concatenate(X), y, seg, seg_names, dom, subj, 0, 64)


def build_espfi():
    print("[ESP-Fi]")
    z = np.load(os.path.join(ROOT, "refs", "espfi_cache.npz"), allow_pickle=True)
    X0, meta = z["X"], z["meta"]
    esp_map = {1: "run", 2: "walk", 3: "jump", 4: "squat", 5: "wave", 6: "turn", 7: "fall"}
    X, y, seg, names, dom, subj = [], [], [], [], [], []
    seg_names = []
    for i in range(len(X0)):
        env, sj, act, trial = [int(v) for v in meta[i]]
        nm = esp_map.get(act)
        if nm is None:
            continue
        w = windows(X0[i], stride=100)       # 950 -> 8 windows
        if w is None:
            continue
        w = pad_sub(w)
        sid = len(seg_names)
        seg_names.append(f"espfi_{i:04d}_e{env}s{sj}a{act}t{trial}")
        X.append(w)
        y.extend([C2I[nm]] * len(w))
        seg.extend([sid] * len(w))
        dom.extend([env - 1] * len(w))
        subj.extend([sj - 1] * len(w))
    save("espfi", np.concatenate(X), y, seg, seg_names, dom, subj, 1, 52)


def build_losnlos():
    print("[LOS/NLOS]")
    z = np.load(os.path.join(ROOT, "refs", "losnlos_cache.npz"), allow_pickle=True)
    X0 = z["X"].astype(np.float16)
    act = z["act"]
    env = z["env"]
    subj = z["subj"]
    trial = [str(t) for t in z["trial"]]
    names = [str(x) for x in z["act_names"]]
    los_map = {"sit": "sit", "fall": "fall", "lie": "lie", "walk": "walk",
               "turn": "turn", "squat": "squat"}
    seg_names = sorted(set(trial))
    seg_of = {t: i for i, t in enumerate(seg_names)}
    y = [C2I[los_map[names[int(a)]]] for a in act]
    save("losnlos", X0, y, [seg_of[t] for t in trial], seg_names,
         env, subj, 2, 30)


def build_3do(max_per_rec: int = 12):
    print("[3DO v2]")
    z = np.load(os.path.join(TOOLS, "raw", "3do_cache_v2.npz"), allow_pickle=True)
    X0, ys, days, recs = z["X"], z["y"], z["day"], z["rec"]
    m = {"background": "empty", "walk": "walk", "sit": "sit", "lie": "lie"}
    day_map = {"d1": 0, "d2": 1, "d3": 2}
    rec_names = sorted(set(str(r) for r in recs))
    rec_of = {r: i for i, r in enumerate(rec_names)}
    X, y, seg, dom = [], [], [], []
    for r in rec_names:
        idx = np.where(recs == r)[0]
        take = np.linspace(0, len(idx) - 1, min(max_per_rec, len(idx))).astype(int)
        idx = idx[take]
        X.append(pad_sub(X0[idx]))
        y.extend([C2I[m[str(v)]] for v in ys[idx]])
        seg.extend([rec_of[r]] * len(idx))
        dom.extend([day_map[str(v)] for v in days[idx]])
    save("3do", np.concatenate(X), y, seg, rec_names, dom,
         [0] * len(y), 3, 52)


def build_p03():
    print("[P03]")
    root = os.path.join(TOOLS, "raw", "capture", "20261119", "S01", "R01", "P03")
    files = sorted(glob.glob(os.path.join(root, "**", "segment_*.csv"), recursive=True))
    X, y, seg, names, dom, subj, qc = [], [], [], [], [], [], []
    seg_names = []
    for f in files:
        base = os.path.basename(f)[:-4]
        parts = base.split("_")
        if len(parts) < 3:
            continue
        lab = parts[2]
        if lab == "stand":
            lab = "sit"
        if lab not in C2I:
            continue
        try:
            _, _, amp, _ = load_csi_csv(f)
        except Exception as e:
            print("  skip", base, e)
            continue
        w = windows(amp[::2], stride=100)
        if w is None:
            continue
        w = pad_sub(w)
        sid = len(seg_names)
        rel = os.path.relpath(f, root).replace("\\", "/")
        seg_names.append(rel)
        # QC
        q = 0
        jp = f[:-4] + ".json"
        if os.path.exists(jp):
            try:
                with open(jp, encoding="utf-8") as fh:
                    st = json.load(fh).get("quality", {}).get("status", "pass")
                q = {"pass": 0, "warn": 1, "fail": 2}.get(st, 1)
            except Exception:
                q = 1
        X.append(w)
        y.extend([C2I[lab]] * len(w))
        seg.extend([sid] * len(w))
        dom.extend([0] * len(w))
        subj.extend([0] * len(w))
        qc.extend([q] * len(w))
    save("p03", np.concatenate(X), y, seg, seg_names, dom, subj, 4, 64, qc)


if __name__ == "__main__":
    t0 = time.time()
    build_sw()
    build_espfi()
    build_losnlos()
    build_3do()
    build_p03()
    print(f"done in {time.time() - t0:.1f}s")
