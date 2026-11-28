#!/usr/bin/env python3
"""核实：误判为跌倒的窗口中，原始线性头跌倒概率 ≥0.80 的数量与中位数。"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

RAW = Path(r"F:\newwork\csi_firmware\tools\raw")
h = np.load(str(RAW / "release_head.npz"), allow_pickle=True)
coef, inter, classes = h["coef"], h["intercept"], list(h["classes"])
mu, sd = h["mu"], h["sd"]

z = np.load(str(RAW / "_paper_emb_cache.npz"), allow_pickle=True)
E, y, seg = z["emb"], z["y"], z["seg"]
dom = np.array([s.split("|")[0] for s in seg])
te = np.where(dom == "P03")[0]

Z = (E[te] - mu) / sd
logits = Z @ coef.T + inter
logits -= logits.max(1, keepdims=True)
P = np.exp(logits)
P /= P.sum(1, keepdims=True)
fall = classes.index("跌倒")
p_fall = P[:, fall]
pred = [classes[i] for i in P.argmax(1)]

mask = np.array([p == "跌倒" for p in pred])
print(f"被判为跌倒的窗口: {mask.sum()}")
print(f"  其中 p_fall >= 0.80: {(p_fall[mask] >= 0.80).sum()}")
print(f"  p_fall 中位数: {np.median(p_fall[mask]):.4f}")
print(f"  其中 p_fall >= 0.99: {(p_fall[mask] >= 0.99).sum()}")

# 段级：段内窗口概率求和后取最大（论文协议）
by = defaultdict(list)
for i, s in zip(te, seg[te]):
    by[s].append(i)
seg_fall, seg_pmax, n_seg = 0, [], 0
for s, idx in by.items():
    ps = P[idx].sum(0)
    k = int(np.argmax(ps))
    if classes[k] == "跌倒":
        seg_fall += 1
        seg_pmax.append(ps[fall] / ps.sum())
print(f"被判为跌倒的录制段: {seg_fall}/{len(by)}")
print(f"  其中跌倒分数 >= 0.80: {sum(1 for v in seg_pmax if v >= 0.80)}")
if seg_pmax:
    print(f"  段级跌倒分数中位数: {np.median(seg_pmax):.4f}")

json.dump({"windows_pred_fall": int(mask.sum()),
           "windows_p_ge_080": int((p_fall[mask] >= 0.80).sum()),
           "window_p_median": float(np.median(p_fall[mask])),
           "segments_pred_fall": seg_fall,
           "segments_p_ge_080": int(sum(1 for v in seg_pmax if v >= 0.80)),
           "segment_p_median": float(np.median(seg_pmax)) if seg_pmax else None},
          open(RAW / "confidence_of_errors.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("已写 confidence_of_errors.json")
