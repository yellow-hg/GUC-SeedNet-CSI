# -*- coding: utf-8 -*-
"""相干门校准后四场景复验（临时脚本）"""
import sys
sys.path.insert(0, r"F:\newwork\csi_firmware\tools")
import numpy as np
from riseednet_model import coherence_score

rng = np.random.default_rng(0)
t = np.arange(200)
clean = (6.5 + 0.2 * np.sin(2 * np.pi * t / 40)[:, None]
         + rng.normal(0, 0.02, (200, 64))).astype(np.float32)
spiky = clean.copy()
spiky[100:104] += 3.0
norm = clean / clean.sum(axis=1, keepdims=True) * 64
z = np.load(r"F:\newwork\refs\espfi_cache.npz", allow_pickle=True)
real = z["X"][0][:200].astype(np.float32)
for name, w in (("干净合成", clean), ("尖刺注入", spiky),
                ("归一化口径", norm), ("真实原始窗", real)):
    r = coherence_score(w)
    print(f"{name}: score={r['score']} accept={r['accept']} "
          f"outliers={r['outlier_ratio']} jump={r['jump_ratio']}")
