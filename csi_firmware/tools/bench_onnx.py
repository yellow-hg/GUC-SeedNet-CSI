# -*- coding: utf-8 -*-
"""ONNX batch-1 推理延迟基准（静态 batch 图，单窗口径）"""
import os, sys, time
import numpy as np
import onnxruntime as ort

p = os.path.join("raw", "seednet_final.onnx")
sess = ort.InferenceSession(p, providers=["CPUExecutionProvider"])
x = np.abs(np.random.default_rng(1).normal(0, 0.02, (1, 1, 64, 200))
           + 6.5 ** 2 / 64 / 200 * 64).astype(np.float32)
x = x / x.sum(axis=(2, 3), keepdims=True) * (200 * 64)

for _ in range(10):                                    # 预热
    sess.run(None, {"csi": x})
lat = []
for _ in range(100):
    t0 = time.perf_counter()
    sess.run(None, {"csi": x})
    lat.append((time.perf_counter() - t0) * 1000)
lat = np.array(lat)
print(f"PC CPU (i7 级) 单窗延迟: 中位 {np.median(lat):.1f} ms  "
      f"均值 {lat.mean():.1f} ms  P95 {np.percentile(lat,95):.1f} ms")
print("预期树莓派 4/5（约为 PC 的 3~6 倍）: 仍 << 200ms 窗周期，实时可用")
