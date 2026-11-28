#!/usr/bin/env python3
"""复算合成回放的三种命中规则 + 两种非跌倒窗汇总口径（不改原脚本）。"""
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

RAW = Path(r"F:\newwork\csi_firmware\tools\raw")
REPEATS = 500
WATCH_TH, CONF_TH = 0.50, 0.80
WATCH_PERSIST, CONF_PERSIST = 5, 3


def state_stream(p):
    out, w_run, c_run = [], 0, 0
    for v in p:
        if v >= CONF_TH:
            c_run += 1
        else:
            c_run = 0
        if v >= WATCH_TH:
            w_run += 1
        else:
            w_run = 0
        out.append("CONFIRMED" if c_run >= CONF_PERSIST else ("WATCH" if w_run >= WATCH_PERSIST else "NONE"))
    return out


z = np.load(str(RAW / "_paper_emb_cache.npz"), allow_pickle=True)
emb, y, seg = z["emb"], z["y"], z["seg"]
dom = np.array([s.split("|")[0] for s in seg])
tr = np.isin(dom, ["P1", "P2"])
mu, sd = emb[tr].mean(0), emb[tr].std(0) + 1e-8
clf = LogisticRegression(max_iter=2000, C=1.0).fit((emb[tr] - mu) / sd, y[tr])
cls = list(clf.classes_)
fi = cls.index("跌倒")
p_all = clf.predict_proba((emb - mu) / sd)[:, fi]

by = defaultdict(list)
for i, s in enumerate(seg):
    by[s].append(i)
segs = [dict(label=str(y[ix[0]]), p=p_all[ix]) for s, ix in by.items() if len(ix) >= WATCH_PERSIST]
falls = [s for s in segs if s["label"] == "跌倒"]
nons = [s for s in segs if s["label"] != "跌倒"]
print(f"段 {len(segs)}（跌倒 {len(falls)}，非跌倒 {len(nons)}）")

rng = np.random.RandomState(0)          # 与原脚本同种子、同顺序
rA, rB, rC, lat, fire, slots, fa_cnt, nons_cnt = [], [], [], [], [], [], 0, 0
share_pool_num, share_pool_den = 0, 0
for _ in range(REPEATS):
    picks = list(rng.choice(len(nons), 9))
    if falls:
        picks.append(len(nons) + int(rng.choice(len(falls))))
    rng.shuffle(picks)
    stream, owner = [], []
    for pi in picks:
        s = nons[pi] if pi < len(nons) else falls[pi - len(nons)]
        stream.extend(s["p"]); owner.extend([pi >= len(nons)] * len(s["p"]))
    p = np.array(stream); owner = np.array(owner)
    st = state_stream(p)
    conf = np.array([v == "CONFIRMED" for v in st])
    slots.append(len(stream))

    fidx = [i for i, o in enumerate(owner) if o]
    start, seg_len = fidx[0], len(fidx)
    # A: 段起点 → 段末后最多 5 窗
    wA = conf[start:min(len(conf), start + seg_len + 5)]
    rA.append(1.0 if wA.any() else 0.0)
    # B: 仅跌倒段内
    wB = conf[start:start + seg_len]
    rB.append(1.0 if wB.any() else 0.0)
    # C: 仅段内，且从非 CONFIRMED 新进入
    new = [conf[i] and (i == 0 or not conf[i - 1]) for i in range(start, start + seg_len)]
    rC.append(1.0 if any(new) else 0.0)
    if wA.any():
        lat.append(int(np.argmax(wA)))

    n_fa = int(conf[~owner].sum())
    nn = int((~owner).sum())
    fa_cnt += n_fa; nons_cnt += nn
    fire.append(n_fa / max(nn / 3600.0, 1e-9))
    share_pool_num += n_fa; share_pool_den += nn

rA, rB, rC = np.array(rA), np.array(rB), np.array(rC)
fire = np.array(fire)
print(f"\n[A] 段起点→段末后5窗（现行）: {int(rA.sum())}/{REPEATS} = {rA.mean()*100:.1f}%")
print(f"[B] 仅跌倒段内             : {int(rB.sum())}/{REPEATS} = {rB.mean()*100:.1f}%")
print(f"[C] 仅段内且为新进入 CONFIRMED: {int(rC.sum())}/{REPEATS} = {rC.mean()*100:.1f}%")
print(f"    差值 A-B={int(rA.sum()-rB.sum())}  B-C={int(rB.sum()-rC.sum())}")
print(f"\n延迟（命中回放，起算段边界）: 中位 {np.median(lat):.0f} 窗 / 均值 {np.mean(lat):.2f}")
print(f"每条流进入状态机的窗数: {min(slots)}–{max(slots)}，中位 {int(np.median(slots))}")
print(f"\n每回放 CONFIRMED 窗时隙/小时: 中位 {np.median(fire):.1f}（= 占比 {np.median(fire)/3600*100:.2f}%）")
print(f"合并全部回放: {share_pool_num}/{share_pool_den} 非跌倒窗处于 CONFIRMED = {share_pool_num/share_pool_den*100:.2f}%")
