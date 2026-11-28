# -*- coding: utf-8 -*-
"""检查 LOS trial 分组、ESP-Fi 帧率、P03 JSON 字段、自采 CSV 长度。"""
import os, sys, json, glob
import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

z = np.load(r"F:\newwork\refs\losnlos_cache.npz", allow_pickle=True)
trial = z["trial"]
u, c = np.unique(trial, return_counts=True)
print("LOS unique trials:", len(u), "windows:", len(trial))
print("counts distribution:", dict(zip(*np.unique(c, return_counts=True))))
for i in range(min(8, len(u))):
    print("  ", u[i], c[i], "act", z["act"][trial == u[i]][0], "env", z["env"][trial == u[i]][0], "subj", z["subj"][trial == u[i]][0])

print("=" * 80)
for p in sorted(glob.glob(r"F:\newwork\csi_firmware\tools\raw\capture\20261119\S01\R01\P03\*\manifest.json"))[:1]:
    with open(p, encoding="utf-8") as f:
        m = json.load(f)
    print(os.path.dirname(p), type(m), (list(m)[:10] if isinstance(m, dict) else len(m)))
    print(json.dumps(m, ensure_ascii=False)[:1200])

print("=" * 80)
js = sorted(glob.glob(r"F:\newwork\csi_firmware\tools\raw\capture\20261119\S01\R01\P03\*\*.json"))
print("json count", len(js))
for p in js[:2]:
    print(os.path.basename(p))
    with open(p, encoding="utf-8") as f:
        print(json.dumps(json.load(f), ensure_ascii=False)[:1500])

print("=" * 80)
# 自采 CSV 帧数分布（抽样 30）
import pandas as pd
lens = []
for f in sorted(glob.glob(r"F:\newwork\csi_firmware\tools\raw\p1_*.csv"))[:30]:
    df = pd.read_csv(f, header=None)
    lens.append(len(df))
print("own frame counts sample:", lens)
print("min/max/mean:", min(lens), max(lens), sum(lens) / len(lens))
