# -*- coding: utf-8 -*-
r"""
实时域诊断 —— 判断"当前位置的数据"和"训练时的 P1"差多远

方法：
  1. 现场采 15 秒 CSI
  2. 计算幅度统计特征（子载波剖面、时间波动、RSSI 等）
  3. 与每个训练域（P1/P2/3DO/ESP-Fi）的分布对比
  4. 输出最相似的域 + 距离

如果最相似域不是 P1，说明当前位置已经偏离训练分布 → 必须重新采数据微调

用法: python diag_live_domain.py --seconds 15
"""
import sys
import time
import argparse
from collections import deque

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import serial

from csi_io import parse_csi_line
from unified_dataset import load_all, csibench_norm, UNIFIED_CN, N_SUB, WIN

DOWN = 2
NEED = WIN * DOWN


def capture(port, baud, seconds, label=""):
    print(f"  采集 {seconds} 秒 {label}…", end="", flush=True)
    buf = deque(maxlen=NEED * 4)
    try:
        ser = serial.Serial(port, baud, timeout=0.2)
        ser.setRTS(False); ser.setDTR(False)
    except Exception as e:
        print(f"\n  串口打不开: {e}")
        return None
    t0 = time.time()
    rssis = []
    while time.time() - t0 < seconds:
        line = ser.readline().decode("utf-8", errors="ignore").strip()
        if not line:
            continue
        p = parse_csi_line(line)
        if p is None:
            continue
        r, iq = p
        if iq.size < 4:
            continue
        a = iq.astype(np.float32).reshape(-1, 2)
        buf.append(np.sqrt(a[:, 0] ** 2 + a[:, 1] ** 2))
        rssis.append(r)
    try:
        ser.close()
    except Exception:
        pass
    print(f" 完成（{len(buf)} 帧）")
    if len(buf) < NEED:
        return None
    A = np.stack(list(buf)[-NEED:])
    A = A[::DOWN][:WIN, :N_SUB]
    return A, float(np.mean(rssis))


def winfeat(A):
    """从 [WIN, K] 幅度算特征向量（与训练同口径）"""
    x = csibench_norm(A.astype(np.float32))
    d = np.diff(x, axis=0)
    v = []
    for arr in (x.std(axis=0), np.abs(d).mean(axis=0), x.mean(axis=0)):
        v += [arr.mean(), arr.std(), np.percentile(arr, 90),
              np.percentile(arr, 10)]
    v += [np.sqrt(np.mean(d ** 2)), np.percentile(np.abs(d), 95)]
    prof = x.mean(axis=0)
    prof = prof / (prof.mean() + 1e-9)
    v += [prof.std(), np.percentile(prof, 90), np.percentile(prof, 10)]
    return np.array(v, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM12")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--seconds", type=float, default=15)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    print("=" * 78)
    print("实时域诊断：当前位置 vs 训练域")
    print("=" * 78)

    # 训练域特征库
    print("\n[1] 加载训练数据，计算各域特征分布")
    X, y, d = load_all(verbose=False)
    dom_names = ["我们P1", "我们P2", "3DO-d1", "3DO-d2", "3DO-d3",
                 "ESP-e1", "ESP-e2", "ESP-e3", "ESP-e4"]
    dom_feats = {}
    for di in sorted(set(d.tolist())):
        idx = np.where(d == di)[0]
        if len(idx) == 0:
            continue
        sub = idx[::max(1, len(idx) // 300)][:300]
        F = np.stack([winfeat(X[i]) for i in sub])
        dom_feats[dom_names[di]] = (F.mean(0), F.std(0) + 1e-6)
        print(f"  {dom_names[di]:<10} {len(sub):>4} 样本")

    # 现场采集（定时自动，无需交互）
    print("\n[2] 现场采集（定时自动）")
    import sys as _s
    def countdown(n, msg):
        print(f"\n  {msg}")
        for i in range(n, 0, -1):
            _s.stdout.write(f"\r  {i:2d} 秒后开始…")
            _s.stdout.flush()
            time.sleep(1)
        print("\r  开始采集                    ")

    live = {}
    countdown(8, "【场景A】请全员离开房间、关门、不要碰板子")
    r = capture(args.port, args.baud, args.seconds, "（空房间）")
    if r:
        live["空房间"] = r

    countdown(10, "【场景B】请一个人站到两板正中间、静止不动")
    r = capture(args.port, args.baud, args.seconds, "（站立）")
    if r:
        live["站立不动"] = r

    countdown(10, "【场景C】同一个人在两板中间来回走动")
    r = capture(args.port, args.baud, args.seconds, "（走动）")
    if r:
        live["来回走动"] = r

    if not live:
        print("\n没有采集到数据")
        return

    # 对比
    print("\n[3] 与训练域的标准化距离（越小越像）")
    print(f"  {'现场场景':<10}" + "".join(f"{k:>10}" for k in dom_feats))
    print("  " + "-" * (10 + 10 * len(dom_feats)))
    for scen, (A, rssi) in live.items():
        fv = winfeat(A)
        line = f"  {scen:<10}"
        for dn, (mu, sd) in dom_feats.items():
            z = np.abs((fv - mu) / sd)
            dist = float(np.mean(np.clip(z, 0, 10)))
            line += f"{dist:>10.2f}"
        print(line)
        print(f"  {'':10}  RSSI={rssi:.0f} dBm  幅度均值={A.mean():.2f}")

    # 最相似域
    print("\n[4] 判定")
    for scen, (A, rssi) in live.items():
        fv = winfeat(A)
        ds = {}
        for dn, (mu, sd) in dom_feats.items():
            z = np.abs((fv - mu) / sd)
            ds[dn] = float(np.mean(np.clip(z, 0, 10)))
        best = min(ds.items(), key=lambda kv: kv[1])
        print(f"  {scen:<10} 最像【{best[0]}】（距离 {best[1]:.2f}）")

    # 结论
    print("\n" + "=" * 78)
    print("结论")
    print("=" * 78)
    p1d = dom_feats.get("我们P1")
    if p1d is None:
        print("  缺 P1 特征，无法判定")
        return
    for scen, (A, rssi) in live.items():
        fv = winfeat(A)
        z = np.abs((fv - p1d[0]) / p1d[1])
        dist = float(np.mean(np.clip(z, 0, 10)))
        verdict = "✅ 接近 P1，模型应可用" if dist < 1.5 else \
                  ("⚠ 中等偏离，准确率会下降" if dist < 3.0 else
                   "❌ 严重偏离 P1，必须重新采数据微调")
        print(f"  {scen:<10} 与 P1 距离 {dist:5.2f}  →  {verdict}")
    print()
    print("  如果出现 ❌，说明当前物理位置已不是训练时的 P1。")
    print("  正确做法：在当前位置每类采 10 段，重新微调模型（约 8 分钟）。")
    print("=" * 78)


if __name__ == "__main__":
    main()
