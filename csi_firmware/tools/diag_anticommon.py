# -*- coding: utf-8 -*-
r"""
抗直射干扰的指标测试

原理：
    直射信号太强时，所有子载波会"一起变"（共模）。
    把共模减掉，剩下的"相对变化"才是人体多径的贡献。

测 6 个指标：
    A1  原始时间 std（当前用的）
    A2  逐帧去共模后的 std           ← 抵消直射
    A3  相邻子载波比值的 std          ← 抵消直射
    P1  原始相位运动量
    P2  相位去线性拟合后的运动量（sanitize） ← 标准做法
    P3  相位去线性后的带内能量占比

用法:
    python diag_anticommon.py --port COM12 --seconds 27
节奏: 静止 9s → 挥手 9s → 静止 9s
"""
import argparse
import sys
import time
from collections import deque

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import serial
from csi_io import parse_csi_line

EPS = 1e-6


def sanitize_phase(P):
    """去掉每个时刻的线性相位（STO/CFO 引起），只留多径部分"""
    T, K = P.shape
    idx = np.arange(K)
    out = np.empty_like(P)
    for t in range(T):
        row = np.unwrap(P[t])
        # 最小二乘拟合直线并减掉
        a, b = np.polyfit(idx, row, 1)
        out[t] = row - (a * idx + b)
    return out


def metrics(A, P, fs):
    T, K = A.shape
    m = {}

    # A1 原始
    m["A1_raw"] = float(A.std(axis=0).mean())

    # A2 逐帧去共模：每帧减掉该帧所有子载波均值
    Ac = A - A.mean(axis=1, keepdims=True)
    # 再除以该帧均值，消除整体强度变化
    An = Ac / (A.mean(axis=1, keepdims=True) + EPS)
    m["A2_demean"] = float(An.std(axis=0).mean())

    # A3 相邻子载波比值
    ratio = A[:, 1:] / (A[:, :-1] + EPS)
    m["A3_ratio"] = float(ratio.std(axis=0).mean())

    # P1 原始相位运动
    Pu = np.unwrap(P, axis=0)
    dP = np.diff(Pu, axis=0)
    m["P1_phase"] = float(np.sqrt(np.mean(dP ** 2)))

    # P2 去线性相位后的运动量
    Ps = sanitize_phase(P)
    dPs = np.diff(Ps, axis=0)
    m["P2_sanitized"] = float(np.sqrt(np.mean(dPs ** 2)))

    # P3 去线性后的带内能量占比
    sig = Ps.mean(axis=1)
    sig = sig - sig.mean()
    n = len(sig)
    win = np.hanning(n)
    spec = np.abs(np.fft.rfft(sig * win)) ** 2
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    tot = spec[1:].sum() + EPS
    band = (freqs >= 0.3) & (freqs <= 5.0)
    m["P3_bandratio"] = float(spec[band].sum() / tot)

    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM12")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--seconds", type=float, default=27)
    ap.add_argument("--fs", type=float, default=200)
    ap.add_argument("--win", type=float, default=1.0)
    args = ap.parse_args()

    try:
        ser = serial.Serial(args.port, args.baud, timeout=0.2)
        ser.setRTS(False)
        ser.setDTR(False)
    except Exception as e:
        print(f"打不开串口: {e}")
        return

    need = int(args.fs * args.win)
    buf = deque(maxlen=need * 4)

    print("=" * 86)
    print("抗直射干扰 6 指标对比")
    print("=" * 86)
    print("节奏： 静止 9 秒 → 挥手 9 秒 → 静止 9 秒")
    print()
    print(f"{'时间':>6}{'幅度':>8}{'A1_raw':>9}{'A2_dmn':>9}{'A3_rat':>9}"
          f"{'P1_ph':>9}{'P2_san':>9}{'P3_br':>8}")
    print("-" * 86)

    rec = []
    t0 = time.time()
    nxt = 0.0

    try:
        while True:
            line = ser.readline().decode("utf-8", errors="ignore").strip()
            if not line:
                continue
            p = parse_csi_line(line)
            if p is None:
                continue
            rssi, iq = p
            if iq.size < 4:
                continue
            a = iq.astype(np.float32).reshape(-1, 2)
            imag, real = a[:, 0], a[:, 1]
            amp = np.sqrt(real ** 2 + imag ** 2)
            ph = np.arctan2(imag, real)
            buf.append((amp, ph))

            el = time.time() - t0
            if el >= args.seconds:
                break
            if el < nxt:
                continue
            nxt = el + 0.5

            if len(buf) < need:
                continue
            arr = list(buf)[-need:]
            A = np.array([x[0] for x in arr])
            P = np.array([x[1] for x in arr])
            m = metrics(A, P, args.fs)
            rec.append((el, m))

            print(f"{el:>6.1f}{A.mean():>8.2f}{m['A1_raw']:>9.3f}"
                  f"{m['A2_demean']:>9.4f}{m['A3_ratio']:>9.3f}"
                  f"{m['P1_phase']:>9.4f}{m['P2_sanitized']:>9.4f}"
                  f"{m['P3_bandratio']:>8.3f}")

    except KeyboardInterrupt:
        pass
    finally:
        try:
            ser.close()
        except Exception:
            pass

    if not rec:
        print("无数据")
        return

    times = np.array([r[0] for r in rec])
    span = times.max() - times.min()
    q1, q2 = times.min() + span / 3, times.min() + 2 * span / 3

    print()
    print("=" * 86)
    print("区分度（静止 vs 挥手）")
    print("=" * 86)
    print(f"{'指标':<16}{'静止均值':>12}{'挥动均值':>12}{'倍数':>9}{'评价':>10}")
    print("-" * 86)

    keys = list(rec[0][1].keys())
    scored = []
    for k in keys:
        v = np.array([r[1][k] for r in rec])
        quiet = np.concatenate([v[times < q1], v[times > q2]])
        act = v[(times >= q1) & (times <= q2)]
        if len(quiet) < 2 or len(act) < 2:
            continue
        qm, am = quiet.mean(), act.mean()
        ratio = max(am, qm) / max(min(am, qm), EPS)   # 取变化幅度（变大变小都算）
        verdict = ("✅ 好" if ratio >= 2.0 else
                   "⚠️ 一般" if ratio >= 1.4 else "❌ 差")
        scored.append((ratio, k))
        print(f"{k:<16}{qm:>12.5f}{am:>12.5f}{ratio:>8.2f}×{verdict:>10}")

    print()
    scored.sort(reverse=True)
    if scored:
        best_ratio, best_k = scored[0]
        print(f"👉 最佳：{best_k}  = {best_ratio:.2f} 倍")
        if best_ratio >= 2.0:
            print("   这个指标可以用！我把它换进看板。")
        else:
            print("   都不够好 → 必须改物理布局：")
            print("     1) 两块板拉开到 2~3 米（目标 RSSI -50~-55）")
            print("     2) 人或板之间不要有金属/显示器")
            print("     3) 板子不要放在同一个金属桌面上（会通过桌面耦合）")


if __name__ == "__main__":
    main()
