# -*- coding: utf-8 -*-
"""检查 3DO v2 / WiFall 标签分布、自采 CSV 形状与采样率、P03 位置。"""
import os
import sys
import glob
import numpy as np
from collections import Counter

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

z = np.load(r"F:\newwork\csi_firmware\tools\raw\3do_cache_v2.npz", allow_pickle=True)
print("3DO v2 keys", z.files)
for k in z.files:
    a = z[k]
    print(k, a.shape, a.dtype)
for k in ["y", "day", "rec"]:
    vals, cnts = np.unique(z[k], return_counts=True)
    print(f"{k}:", dict(zip(vals.tolist(), cnts.tolist())))
print("X range", float(z["X"].min()), float(z["X"].max()))

print("=" * 80)
z = np.load(r"F:\newwork\refs\wifall_cache.npz", allow_pickle=True)
for k in ["act", "subj", "split", "label"]:
    vals, cnts = np.unique(z[k], return_counts=True)
    print(f"wifall {k}:", dict(zip(vals.tolist(), cnts.tolist())))

print("=" * 80)
raw = r"F:\newwork\csi_firmware\tools\raw"
files = sorted(glob.glob(os.path.join(raw, "p1_walk_*.csv")))[:3]
for f in files:
    print(os.path.basename(f), os.path.getsize(f))
    with open(f, "r", encoding="utf-8", errors="replace") as fh:
        for i in range(3):
            line = fh.readline().rstrip()
            print("   ", line[:200])
    # count rows
    with open(f, "r", encoding="utf-8", errors="replace") as fh:
        n = sum(1 for _ in fh)
    print("    rows=", n)

print("=" * 80)
for pat in ["capture/**/*.csv", "**/p03*.csv", "**/P03*"]:
    hits = glob.glob(os.path.join(r"F:\newwork", pat), recursive=True)[:10]
    print(pat, hits)
