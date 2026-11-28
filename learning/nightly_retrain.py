# -*- coding: utf-8 -*-
"""nightly_retrain.py —— 夜间重训线性头（CPU，<3 分钟，断点可恢复）。

数据：原始训练集嵌入（--base-npz，若缺省则只用已确认的在线样本）
    + data/train_pool/ 下 human_*.npz（权重 1.0）与 auto_*.npz（权重 0.5）。
切分：按 seg_id 分组（同段不跨侧），并断言 train∩test=∅。
产出：data/nightly/onsite_head_candidate.npz（候选，不自动上线）。
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

from common import (CFG, DATA, NIGHTLY, TRAIN_POOL, ensure_dirs, group_split,
                    leak_check, load_npz, log, macro_f1, false_positive_rate,
                    read_json, save_npz, sha1, today, write_json)

STATE = NIGHTLY / "state.json"
CAND = NIGHTLY / "onsite_head_candidate.npz"
FALL = 7


def _load_pool_rows() -> dict:
    files = sorted(glob.glob(str(TRAIN_POOL / "*.npz")))
    if not files:
        return {}
    keys = ["emb", "label", "weight", "seg_id", "source"]
    acc = {k: [] for k in keys}
    for f in files:
        d = load_npz(__import__("pathlib").Path(f))
        for k in keys:
            acc[k].append(d[k])
    out = {k: np.concatenate(v, axis=0) for k, v in acc.items() if v}
    out["emb"] = out["emb"].astype(np.float32)
    out["weight"] = out["weight"].astype(np.float32)
    out["label"] = out["label"].astype(np.int64)
    return out


def _train_softmax(X, y, w, n_classes, epochs, lr, l2, seed=0):
    rng = np.random.RandomState(seed)
    W = (rng.randn(X.shape[1], n_classes) * 0.01).astype(np.float64)
    b = np.zeros(n_classes, np.float64)
    Y = np.zeros((y.size, n_classes)); Y[np.arange(y.size), y] = 1.0
    sw = w / (w.sum() + 1e-12)
    for _ in range(epochs):
        logits = X @ W + b
        logits -= logits.max(1, keepdims=True)
        P = np.exp(logits); P /= P.sum(1, keepdims=True)
        G = (P - Y) * sw[:, None]
        W -= lr * (X.T @ G + l2 * W)
        b -= lr * G.sum(0)
    return W, b


def run(base_npz: str | None = None, force=False, epochs=400, lr=0.5, l2=1e-3,
        n_classes=9, test_ratio=0.2) -> dict:
    ensure_dirs()
    day = today()
    st = read_json(STATE, {"day": day, "phases": []}) or {}
    if st.get("day") != day:
        st = {"day": day, "phases": []}
    if force:
        st = {"day": day, "phases": []}
    done = set(st.get("phases", []))

    def mark(p):
        if p not in st["phases"]:
            st["phases"].append(p)
        write_json(STATE, st)

    try:
        if True:
            parts = []
            base_n = 0
            if base_npz and os.path.isfile(base_npz):
                d = load_npz(__import__("pathlib").Path(base_npz))
                parts.append({"emb": d["emb"].astype(np.float32), "label": d["label"].astype(np.int64),
                              "weight": np.ones(d["label"].size, np.float32),
                              "seg_id": d["seg_id"].astype(str), "source": np.array(["base"] * d["label"].size)})
                base_n = int(d["label"].size)
            pool = _load_pool_rows()
            if pool:
                parts.append(pool)
            if not parts:
                msg = "no training data (需要 --base-npz 或 train_pool 样本)"
                st["status"] = "failed"; st["error"] = msg; write_json(STATE, st)
                log(msg); return {"ok": False, "error": msg}
            d = {k: np.concatenate([p[k] for p in parts if k in p], axis=0) for k in ("emb", "label", "weight", "seg_id")}
            src = np.concatenate([p["source"] for p in parts])
            log(f"loaded {d['label'].size} samples (base={base_n}, pool={d['label'].size - base_n})")
            mark("load")

        if True:
            tr, te = group_split(d["seg_id"], test_ratio=test_ratio, seed=0)
            lk = leak_check(tr, te, d["seg_id"])
            assert lk["pass"], f"segment leak: {lk['overlap']}"
            # 第二重断言：哈希级互斥
            h_tr = set(sha1(e) for e in np.round(d["emb"][tr], 4))
            h_te = set(sha1(e) for e in np.round(d["emb"][te], 4))
            assert not (h_tr & h_te), "window-hash leak between train and test"
            man = {"n": int(d["label"].size), "n_train": int(tr.sum()), "n_test": int(te.sum()),
                   "seg_leak": lk, "hash_leak": 0,
                   "sources": {s: int((src == s).sum()) for s in set(src.tolist())}}
            mark("split")

        if True:
            mu = d["emb"][tr].mean(0); sd = d["emb"][tr].std(0) + 1e-6
            Xtr = ((d["emb"][tr] - mu) / sd).astype(np.float64)
            W, b = _train_softmax(Xtr, d["label"][tr], d["weight"][tr], n_classes, epochs, lr, l2)
            mark("train")

        if True:
            Xte = ((d["emb"][te] - mu) / sd).astype(np.float64)
            pred = (Xte @ W + b).argmax(1)
            m = {"acc": float((pred == d["label"][te]).mean()),
                 "macro_f1": macro_f1(d["label"][te], pred, n_classes),
                 "fall_fpr": false_positive_rate(d["label"][te], pred, FALL),
                 "n_eval": int(te.sum())}
            mark("evaluate")

        if True:
            version = f"onsite_{day.replace('-', '')}_{int(d['label'].size)}"
            save_npz(CAND, W=W, b=b, mean=mu, std=sd, classes=np.arange(n_classes),
                     metrics=np.array([json.dumps(m)], dtype="U512"),
                     manifest=np.array([json.dumps(man)], dtype="U4096"),
                     version=np.array([version]), created=np.array([day]))
            save_npz(NIGHTLY / f"candidate_{day}.npz", W=W, b=b, mean=mu, std=sd,
                     classes=np.arange(n_classes),
                     metrics=np.array([json.dumps(m)], dtype="U512"),
                     manifest=np.array([json.dumps(man)], dtype="U4096"),
                     version=np.array([version]), created=np.array([day]))
            mark("save")

        st["status"] = "candidate_ready"
        st["metrics"] = m
        st["version"] = version
        write_json(STATE, st)
        log(json.dumps({"version": version, **m, "leak": man.get("seg_leak", "resumed")}, ensure_ascii=False))
        return {"ok": True, "version": version, "metrics": m, "manifest": man}
    except Exception as e:  # 夜间任务失败不影响白天服务
        st["status"] = "failed"; st["error"] = repr(e); write_json(STATE, st)
        log(f"FAILED: {e!r}")
        return {"ok": False, "error": repr(e)}


def main(argv=None):
    ap = argparse.ArgumentParser(description="夜间重训线性头（候选，不自动上线）")
    ap.add_argument("--base-npz", default=str(DATA / "base_train.npz"))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--lr", type=float, default=0.5)
    ap.add_argument("--l2", type=float, default=1e-3)
    ap.add_argument("--n-classes", type=int, default=9)
    a = ap.parse_args(argv)
    r = run(a.base_npz, a.force, a.epochs, a.lr, a.l2, a.n_classes)
    return 0 if r.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
