#!/usr/bin/env python3
"""3DO 修正评估：补 Day1 按录制分组留出（同天未见录制参照）+ 两种段级规则分开报。"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold

RAW = Path(r"F:\newwork\csi_firmware\tools\raw")
z = np.load(str(RAW / "3do_embed_v2.npz"), allow_pickle=True)
E, y, day, rec = z["E"], z["y"], z["day"], z["rec"]
classes = sorted(set(y))
print("嵌入:", E.shape, "| 类别:", classes, "| 天:", sorted(set(day)))


def fit_head(Etr, ytr):
    mu, sd = Etr.mean(0), Etr.std(0) + 1e-8
    clf = LogisticRegression(max_iter=3000, C=1.0).fit((Etr - mu) / sd, ytr)
    return clf, mu, sd


def seg_metrics(by_rec):
    """两种段级规则：①真实类票数过半 ②取票数最多的类别。"""
    strict = argmax = 0
    for r, (t, pl) in by_rec.items():
        votes = defaultdict(int)
        for p in pl:
            votes[p] += 1
        n = len(pl)
        if votes[t] > n / 2:
            strict += 1
        if max(votes, key=votes.get) == t:
            argmax += 1
    return strict, argmax, len(by_rec)


out = {}
# ── A. 全部 Day1 训练 → Day1（回代）/ Day2 / Day3 ──
tr = day == "d1"
clf, mu, sd = fit_head(E[tr], y[tr])
for d in ("d1", "d2", "d3"):
    m = day == d
    P = clf.predict((E[m] - mu) / sd)
    acc = accuracy_score(y[m], P)
    f1 = f1_score(y[m], P, average="macro")
    by = defaultdict(lambda: [None, []])
    for r, t, p in zip(rec[m], y[m], P):
        by[r][0] = t
        by[r][1].append(p)
    strict, argmax_, nrec = seg_metrics({r: (v[0], v[1]) for r, v in by.items()})
    out[d] = {"windows": int(m.sum()), "window_acc": round(acc * 100, 2), "macro_f1": round(f1, 3),
              "recordings": nrec, "rec_true_majority": f"{strict}/{nrec}",
              "rec_argmax_correct": f"{argmax_}/{nrec}",
              "note": "training windows (resubstitution)" if d == "d1" else "held-out day"}
    print(f"  {d}: 窗{m.sum():5d} 窗级{acc*100:6.2f}% 宏F1 {f1:.3f} | 真实类过半 {strict}/{nrec} | 取最多类 {argmax_}/{nrec}"
          + ("  ← 训练数据回代" if d == "d1" else ""))

# ── B. Day1 按录制分组 5 折 → 同天未见录制 ──
m1 = np.where(tr)[0]
gkf = GroupKFold(n_splits=5)
accs, f1s = [], []
for trn, val in gkf.split(E[m1], y[m1], groups=rec[m1]):
    c, m_, s_ = fit_head(E[m1][trn], y[m1][trn])
    P = c.predict((E[m1][val] - m_) / s_)
    accs.append(accuracy_score(y[m1][val], P))
    f1s.append(f1_score(y[m1][val], P, average="macro"))
out["d1_heldout_recording"] = {
    "folds": 5,
    "window_acc_mean": round(float(np.mean(accs)) * 100, 2),
    "window_acc_sd": round(float(np.std(accs, ddof=1)) * 100, 2),
    "macro_f1_mean": round(float(np.mean(f1s)), 3),
    "note": "same-day, unseen recordings (grouped 5-fold on Day 1)",
}
print(f"\n  Day1 同天未见录制（按录制分组 5 折）: {np.mean(accs)*100:.2f}% ± {np.std(accs, ddof=1)*100:.2f} | 宏F1 {np.mean(f1s):.3f}")

(RAW / "three_dataset_3do_v2.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print("\n已写 three_dataset_3do_v2.json")
for k, v in out.items():
    print("   ", k, v)
