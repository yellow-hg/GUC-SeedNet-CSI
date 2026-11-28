# -*- coding: utf-8 -*-
"""段级评测：窗口 logits 聚合到录制段，支持标签空间掩码、TTA、选择性预测。"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from omni_csi.data import Corpus, make_input
from omni_csi.ontology import CLASSES, DATASETS


@torch.no_grad()
def predict_segments(model, corpora: dict[str, Corpus], name: str,
                     segments: list[int], tta=None, batch_segs: int = 64,
                     max_windows_per_seg: int | None = None,
                     allowed: list[int] | None = None,
                     pool: str = "mean",
                     device="cuda") -> dict:
    """返回段级 full logits（未掩码）、段标签、段 id、窗口级置信度。"""
    c = corpora[name]
    seg2idx = c.seg_to_idx()
    labels = c.seg_label()
    model.eval()

    seg_ids = [s for s in segments if s in seg2idx]
    if not seg_ids:
        return {"seg": [], "y": [], "logits": np.zeros((0, len(CLASSES))),
                "win_conf": [], "name": name}

    if tta is not None and hasattr(tta, "reset"):
        tta.reset()

    out_logits = {}
    win_confs = defaultdict(list)
    for start in range(0, len(seg_ids), batch_segs):
        chunk = seg_ids[start:start + batch_segs]
        idx, owner = [], []
        for si, s in enumerate(chunk):
            ids = seg2idx[s]
            if max_windows_per_seg is not None and len(ids) > max_windows_per_seg:
                sel = np.linspace(0, len(ids) - 1, max_windows_per_seg).astype(int)
                ids = [ids[i] for i in sel]
            idx.extend(ids)
            owner.extend([si] * len(ids))
        idx = np.asarray(idx, np.int64)
        owner = np.asarray(owner, np.int64)

        X = c.X[idx]
        k = c.k_real
        inp = make_input(X, k, train=False, channels=getattr(model, "in_ch", 4)).to(device)
        out = model(inp)
        z, logits = out["z"], out["logits"]

        active = torch.zeros(len(CLASSES), dtype=torch.bool, device=device)
        allow = allowed if allowed is not None else [CLASSES.index(x) for x in DATASETS[name]["classes"]]
        active[allow] = True
        active_b = active[None, :].expand(len(z), -1)

        if tta is not None:
            z, logits = tta.adapt(z, logits, active_b, model)

        probs = F.softmax(logits.masked_fill(~active_b, -1e4), dim=1)
        conf = probs.max(dim=1).values.detach().cpu().numpy()
        logits_np = logits.detach().cpu().numpy()
        for si in range(len(chunk)):
            m = owner == si
            arr = logits_np[m]
            if pool == "max":
                agg = arr.max(axis=0)
            elif pool == "median":
                agg = np.median(arr, axis=0)
            elif pool == "center":
                agg = arr[len(arr) // 2]
            elif pool == "maxprob":
                p = np.exp(arr - arr.max(1, keepdims=True))
                p /= p.sum(1, keepdims=True)
                agg = arr[np.argmax(p.max(1))]
            else:
                agg = arr.mean(axis=0)
            out_logits[chunk[si]] = agg
            win_confs[chunk[si]].extend(conf[m].tolist())

    y = [int(labels[s]) for s in seg_ids]
    L = np.stack([out_logits[s] for s in seg_ids])
    return {"seg": seg_ids, "y": y, "logits": L,
            "win_conf": [win_confs[s] for s in seg_ids], "name": name}


def mask_logits(logits: np.ndarray, allowed: list[int]) -> np.ndarray:
    out = np.full_like(logits, -1e9)
    out[:, allowed] = logits[:, allowed]
    return out


def segment_metrics(res: dict, allowed: list[int] | None = None) -> dict:
    """在允许类集合上计算段级指标。allowed 缺省为该数据集全集。"""
    name = res["name"]
    if allowed is None:
        allowed = [CLASSES.index(x) for x in DATASETS[name]["classes"]]
    L = mask_logits(res["logits"], allowed)
    pred = L.argmax(1)
    y = np.asarray(res["y"])
    labels = sorted(set(allowed) | set(y.tolist()))
    acc = accuracy_score(y, pred) if len(y) else float("nan")
    f1 = f1_score(y, pred, labels=labels, average="macro", zero_division=0) if len(y) else float("nan")
    per = {}
    for i in allowed:
        m = y == i
        per[CLASSES[i]] = float((pred[m] == i).mean()) if m.sum() else None
    cm = confusion_matrix(y, pred, labels=allowed)
    # ECE（段级，最大概率）
    probs = np.exp(L - L.max(1, keepdims=True))
    probs /= probs.sum(1, keepdims=True)
    conf = probs.max(1)
    correct = (pred == y).astype(float)
    ece = 0.0
    for lo in np.linspace(0, 1, 11)[:-1]:
        m = (conf >= lo) & (conf < lo + 0.1)
        if m.sum():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    fall = CLASSES.index("fall")
    fall_f1 = None
    if fall in allowed and (y == fall).sum():
        tp = ((pred == fall) & (y == fall)).sum()
        fp = ((pred == fall) & (y != fall)).sum()
        fn = ((pred != fall) & (y == fall)).sum()
        fall_f1 = float(2 * tp / max(2 * tp + fp + fn, 1))
    return {
        "n_seg": int(len(y)),
        "acc": float(acc),
        "macro_f1": float(f1),
        "ece": float(ece),
        "fall_f1": fall_f1,
        "per_class_recall": per,
        "confusion": cm.tolist(),
        "allowed": [CLASSES[i] for i in allowed],
    }


def selective_metrics(res: dict, allowed: list[int], tau: float) -> dict:
    """拒识阈值 tau（score=1-maxprob <= tau 接收）。"""
    L = mask_logits(res["logits"], allowed)
    probs = np.exp(L - L.max(1, keepdims=True))
    probs /= probs.sum(1, keepdims=True)
    conf = probs.max(1)
    pred = probs.argmax(1)
    y = np.asarray(res["y"])
    accept = (1 - conf) <= tau
    cov = float(accept.mean())
    sel_acc = float((pred[accept] == y[accept]).mean()) if accept.sum() else float("nan")
    risk = float((pred[accept] != y[accept]).mean()) if accept.sum() else float("nan")
    return {"tau": float(tau), "coverage": cov, "selective_acc": sel_acc, "selective_risk": risk}


def evaluate_corpora(model, corpora: dict[str, Corpus], splits: dict[str, tuple],
                     which: int = 2, tta=None, allowed: list[int] | None = None,
                     device="cuda") -> dict:
    """which: 0 train / 1 val / 2 test。返回每个数据集的指标。"""
    out = {}
    for name, (tr, va, te) in splits.items():
        segs = [tr, va, te][which]
        if not segs:
            continue
        res = predict_segments(model, corpora, name, segs, tta=tta,
                               allowed=allowed, device=device)
        out[name] = segment_metrics(res, allowed)
    return out
