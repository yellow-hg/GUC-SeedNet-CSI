# -*- coding: utf-8 -*-
"""审计四个数据集的缓存结构、类别/域/受试者分布。只读，不写数据。"""
import os
import sys
import json
import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PATHS = [
    r"F:\newwork\refs\espfi_cache.npz",
    r"F:\newwork\refs\losnlos_cache.npz",
    r"F:\newwork\refs\3do_cache.npz",
    r"F:\newwork\refs\wifall_cache.npz",
    r"F:\newwork\csi_firmware\tools\raw\3do_cache_v2.npz",
]


def describe(p):
    print("=" * 90)
    print(p, "exists=", os.path.exists(p))
    if not os.path.exists(p):
        return
    z = np.load(p, allow_pickle=True)
    print("keys:", z.files)
    for k in z.files:
        a = z[k]
        print(f"  [{k}] shape={getattr(a, 'shape', None)} dtype={getattr(a, 'dtype', None)}")
        if a.dtype.kind in "iuf" and a.ndim == 1 and a.size <= 64:
            vals, cnts = np.unique(a, return_counts=True)
            print("      values:", dict(zip(vals.tolist(), cnts.tolist())))
        elif a.dtype.kind in "iuf" and a.ndim == 2 and a.shape[1] <= 8:
            for c in range(a.shape[1]):
                vals, cnts = np.unique(a[:, c], return_counts=True)
                if len(vals) <= 20:
                    print(f"      col{c}:", dict(zip(vals.tolist(), cnts.tolist())))
        elif a.dtype.kind in "OUS" and a.size <= 64:
            print("      values:", a.tolist())


for p in PATHS:
    describe(p)

# 自采 CSV 清点
print("=" * 90)
raw = r"F:\newwork\csi_firmware\tools\raw"
import glob
from collections import Counter
cnt = Counter()
for f in glob.glob(os.path.join(raw, "p[12]_*.csv")):
    base = os.path.basename(f)
    parts = base.split("_")
    if len(parts) >= 2:
        cnt[(parts[0], parts[1])] += 1
print("own csv counts:", json.dumps({f"{k[0]}/{k[1]}": v for k, v in sorted(cnt.items())}, ensure_ascii=False))
print("own csv total:", sum(cnt.values()))
print("p03 csv:", len(glob.glob(os.path.join(raw, "p03_*.csv"))))
