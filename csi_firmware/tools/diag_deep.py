# -*- coding: utf-8 -*-
r"""
实时数据深度诊断 —— 逐环节对比，找出"无人判不出"的原因

对比五个环节：
  ① 原始帧数 / 子载波数
  ② 幅度绝对值（与 P1 空房间对比）
  ③ 归一化后的统计
  ④ 每个单模型的预测
  ⑤ 集成预测

用法: python diag_deep.py --seconds 20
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

from csi_io import parse_csi_line, load_csi_csv
from unified_dataset import csibench_norm, UNIFIED_CN, N_SUB, WIN
from shouwangnet_v3 import ShouWangNetV3
from shouwangnet_v4 import ShouWangNetV4
from cnn_model import CSICNN

DOWN = 2
NEED = WIN * DOWN


def capture(port, baud, seconds):
    buf = deque(maxlen=NEED * 6)
    try:
        ser = serial.Serial(port, baud, timeout=0.2)
        ser.setRTS(False); ser.setDTR(False)
    except Exception as e:
        print(f"  串口打不开: {e}")
        return None, None
    t0 = time.time()
    rssis, nsubs = [], []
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
        amp = np.sqrt(a[:, 0] ** 2 + a[:, 1] ** 2)
        buf.append(amp)
        rssis.append(r)
        nsubs.append(amp.size)
    try:
        ser.close()
    except Exception:
        pass
    return list(buf), (np.array(rssis), np.array(nsubs))


def load_models(dev):
    nets = []
    for path, arch in [("raw/cnn_v1.pth", "cnn"), ("raw/pro_v1.pth", "v3"),
                       ("raw/pro_v2b.pth", "v3"), ("raw/pro_v3.pth", "v4")]:
        try:
            ck = torch.load(path, map_location=dev, weights_only=False)
            if arch == "v3":
                net = ShouWangNetV3(n_sub=N_SUB, window=WIN, n_class=9,
                                    n_domain=9, use_domain_head=True)
            elif arch == "cnn":
                net = CSICNN(n_sub=N_SUB, window=WIN, n_class=9)
            else:
                net = ShouWangNetV4(n_sub=N_SUB, window=WIN, n_class=9)
            net.load_state_dict(ck["state"])
            net.eval()
            nets.append((path.split("/")[-1],
                         float(ck.get("temperature", 1.0)), net))
        except Exception as e:
            print(f"  {path} 加载失败: {e}")
    return nets


def predict(nets, A, dev):
    """A: [WIN, K] 幅度矩阵"""
    x = csibench_norm(A.astype(np.float32))
    t = torch.from_numpy(x).unsqueeze(0).unsqueeze(0).permute(0, 1, 3, 2)
    res = []
    ps = []
    for name, T, net in nets:
        with torch.no_grad():
            lo = net(t)["act"] / T
            prob = torch.softmax(lo, 1)[0].numpy()
        ps.append(prob)
        i = int(prob.argmax())
        res.append((name, UNIFIED_CN[i], float(prob[i])))
    ens = np.mean(np.stack(ps), axis=0)
    i = int(ens.argmax())
    res.append(("集成", UNIFIED_CN[i], float(ens[i])))
    return res, ens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM12")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    torch.set_num_threads(14)
    dev = args.device

    print("=" * 80)
    print("实时数据深度诊断")
    print("=" * 80)

    # ---------- 1. 采集 ----------
    print(f"\n[1] 采集 {args.seconds} 秒（当前应为空房间）…")
    frames, (rssis, nsubs) = capture(args.port, args.baud, args.seconds)
    if not frames:
        print("  没采到数据")
        return
    print(f"  帧数 {len(frames)}")
    print(f"  RSSI: 均值 {rssis.mean():.0f} dBm  "
          f"范围 {rssis.min():.0f}~{rssis.max():.0f}")
    print(f"  子载波数: 众数 {np.bincount(nsubs).argmax()}  "
          f"范围 {nsubs.min()}~{nsubs.max()}")
    print(f"  实际采样率 ≈ {len(frames)/args.seconds:.0f} Hz")

    # ---------- 2. 幅度对比 ----------
    print("\n[2] 幅度绝对值对比")
    A_all = np.stack([f for f in frames if f.size == nsubs.max()])
    print(f"  实时数据: {A_all.shape}  均值 {A_all.mean():.2f}  "
          f"标准差 {A_all.std():.2f}")

    import glob
    for tag, label in (("empty", "P1 空房间"), ("walk", "P1 行走"),
                       ("fall", "P1 跌倒")):
        fs = sorted(glob.glob(f"raw/p1_{tag}_*.csv"))
        if not fs:
            continue
        ts_, r_, amp_, ph_ = load_csi_csv(fs[0])
        print(f"  {label}: {amp_.shape}  均值 {amp_.mean():.2f}  "
              f"标准差 {amp_.std():.2f}  （对比用第 1 段）")

    # ---------- 3. 逐个窗口预测 ----------
    print("\n[3] 用实时数据做多次预测（每次 2 秒窗口）")
    nets = load_models(dev)
    print(f"  已加载 {len(nets)} 个模型\n")

    n_win = min(6, len(A_all) // NEED)
    if n_win < 1:
        print(f"  数据不足（需要 {NEED} 帧，只有 {len(A_all)}）")
        return

    all_ens = []
    for w in range(n_win):
        seg = A_all[w * NEED:(w + 1) * NEED]
        seg = seg[::DOWN][:WIN]
        if seg.shape[0] < WIN:
            continue
        K = seg.shape[1]
        if K >= N_SUB:
            seg = seg[:, :N_SUB]
        else:
            pad = np.zeros((seg.shape[0], N_SUB - K), dtype=seg.dtype)
            seg = np.concatenate([seg, pad], axis=1)
        res, ens = predict(nets, seg, dev)
        all_ens.append(ens)
        line = f"  窗口{w+1}: "
        for name, cls, conf in res:
            line += f"{name[:6]}:{cls}({conf*100:.0f}%) "
        print(line)

    if all_ens:
        m = np.mean(np.stack(all_ens), axis=0)
        print("\n[4] 所有窗口平均后的 9 类概率")
        for i in np.argsort(m)[::-1]:
            bar = "█" * int(m[i] * 40)
            print(f"  {UNIFIED_CN[i]:<4} {m[i]*100:5.1f}%  {bar}")

    # ---------- 5. 诊断结论 ----------
    print("\n" + "=" * 80)
    print("诊断结论")
    print("=" * 80)
    live_mean = A_all.mean()
    fs = sorted(glob.glob("raw/p1_empty_*.csv"))
    p1_empty_mean = None
    if fs:
        _, _, amp_, _ = load_csi_csv(fs[0])
        p1_empty_mean = amp_.mean()
        ratio = live_mean / p1_empty_mean
        print(f"  实时幅度 {live_mean:.2f}  vs  P1空房间基线 {p1_empty_mean:.2f}  "
              f"(比 {ratio:.2f}×)")
        if ratio < 0.75:
            print("  ⚠ 实时幅度明显偏低 —— 可能有人/有物体改变多径，")
            print("    或板子位置/朝向与采集 P1 时不同")
        elif ratio > 1.3:
            print("  ⚠ 实时幅度明显偏高 —— 可能存在额外的反射体")
        else:
            print("  ✅ 幅度水平接近 P1 基线")

    if all_ens:
        m = np.mean(np.stack(all_ens), axis=0)
        top = int(m.argmax())
        print(f"\n  集成平均最高类: {UNIFIED_CN[top]} ({m[top]*100:.1f}%)")
        if UNIFIED_CN[top] == "无人":
            print("  ✅ 判为「无人」，但置信度不足被拒识")
            print("  → 解决：降低拒识阈值，或增加空房间样本训练")
        else:
            print(f"  ❌ 判成了「{UNIFIED_CN[top]}」，不是「无人」")
            print("  → 说明当前环境与 P1 空房间分布不同，需要重新校准")
    print("=" * 80)


if __name__ == "__main__":
    main()
