# -*- coding: utf-8 -*-
r"""
多指标灵敏度对比 —— 找出对"人挥手"最敏感的指标

同时计算 6 种候选指标，边测边打印，最后自动报告哪个指标区分度最高。

用法:
    python diag_multi.py --port COM12 --seconds 30

建议动作：
    前 8 秒  站着不动
    中间 8 秒  不停挥手
    最后 8 秒  再站着不动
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


def metrics(A, P, fs):
    """A: 幅度 (T,K)   P: 相位 (T,K)   fs: 采样率"""
    T, K = A.shape
    m = {}

    # M1 原始时间标准差（当前用的）
    m["M1_raw_std"] = float(A.std(axis=0).mean())

    # M2 归一化时间标准差：每个子载波除以自己的均值
    mean_sub = A.mean(axis=0) + EPS
    An = A / mean_sub
    m["M2_norm_std"] = float(An.std(axis=0).mean())

    # M3 归一化后取"最敏感的几个子载波"的平均
    ns = An.std(axis=0)
    m["M3_top10_norm"] = float(np.sort(ns)[-10:].mean())

    # M4 均值幅度序列的运动频带能量占比（0.3~5 Hz）
    sig = A.mean(axis=1)
    sig = sig - sig.mean()
    n = len(sig)
    win = np.hanning(n)
    spec = np.abs(np.fft.rfft(sig * win)) ** 2
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    total = spec[1:].sum() + EPS
    band = (freqs >= 0.3) & (freqs <= 5.0)
    m["M4_band_ratio"] = float(spec[band].sum() / total)

    # M5 带内绝对能量（归一化后）
    m["M5_band_energy"] = float(np.sqrt(spec[band].sum()) / n * 100)

    # M6 相位变化能量（解缠后帧间差分）
    if P is not None:
        Pu = np.unwrap(P, axis=0)
        dP = np.diff(Pu, axis=0)
        m["M6_phase_motion"] = float(np.sqrt(np.mean(dP ** 2)))
        # 相位带内能量
        ps = Pu.mean(axis=1)
        ps = ps - ps.mean()
        pspec = np.abs(np.fft.rfft(ps * win)) ** 2
        ptot = pspec[1:].sum() + EPS
        m["M7_phase_band"] = float(pspec[band].sum() / ptot)
    else:
        m["M6_phase_motion"] = 0.0
        m["M7_phase_band"] = 0.0

    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM12")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--seconds", type=float, default=30)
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

    # 实际采样率估计
    t_first = None
    n_frames = 0

    print("=" * 92)
    print("多指标灵敏度对比")
    print("=" * 92)
    print("动作安排： 静止 8 秒 → 挥手 8 秒 → 静止 8 秒")
    print()
    hdr = (f"{'时间':>6}{'M1_raw':>9}{'M2_norm':>9}{'M3_top':>9}"
           f"{'M4_band':>9}{'M5_ben':>9}{'M6_ph':>9}{'M7_phb':>9}")
    print(hdr)
    print("-" * 92)

    records = []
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
            now = time.time()
            if t_first is None:
                t_first = now
            n_frames += 1
            buf.append((now, amp, ph))

            el = now - t0
            if el >= args.seconds:
                break
            if el < nxt:
                continue
            nxt = el + 0.5
            if len(buf) < need:
                continue

            arr = list(buf)[-need:]
            A = np.array([x[1] for x in arr])
            P = np.array([x[2] for x in arr])
            # 实际采样率
            dur = arr[-1][0] - arr[0][0]
            fs_act = (len(arr) - 1) / dur if dur > 0 else args.fs

            m = metrics(A, P, fs_act)
            records.append((el, m))

            print(f"{el:>6.1f}{m['M1_raw_std']:>9.3f}{m['M2_norm_std']:>9.4f}"
                  f"{m['M3_top10_norm']:>9.4f}{m['M4_band_ratio']:>9.3f}"
                  f"{m['M5_band_energy']:>9.2f}{m['M6_phase_motion']:>9.4f}"
                  f"{m['M7_phase_band']:>9.3f}")

    except KeyboardInterrupt:
        pass
    finally:
        try:
            ser.close()
        except Exception:
            pass

    if not records:
        print("没有采到样本")
        return

    # ---------- 自动分析：前后段 vs 中间段 ----------
    print()
    print("=" * 92)
    print("区分度分析（前 1/3 = 静止，中 1/3 = 挥手，后 1/3 = 静止）")
    print("=" * 92)

    times = np.array([r[0] for r in records])
    tmin, tmax = times.min(), times.max()
    span = tmax - tmin
    q1, q2 = tmin + span / 3, tmin + 2 * span / 3

    keys = list(records[0][1].keys())
    print(f"{'指标':<18}{'静止段均值':>12}{'挥手段均值':>12}{'倍数':>9}{'评价':>10}")
    print("-" * 92)

    best_key, best_ratio = None, 0
    for k in keys:
        vals = np.array([r[1][k] for r in records])
        quiet = np.concatenate([vals[times < q1], vals[times > q2]])
        active = vals[(times >= q1) & (times <= q2)]
        if len(quiet) < 2 or len(active) < 2:
            continue
        q_mean = quiet.mean()
        a_mean = active.mean()
        ratio = a_mean / max(q_mean, EPS)
        verdict = ("✅ 好" if ratio >= 2.0 else
                   "⚠️ 一般" if ratio >= 1.4 else "❌ 差")
        print(f"{k:<18}{q_mean:>12.4f}{a_mean:>12.4f}{ratio:>8.2f}×{verdict:>10}")
        if ratio > best_ratio:
            best_ratio, best_key = ratio, k

    print()
    if best_key:
        print(f"👉 最灵敏的指标是 【{best_key}】，挥手/静止 = {best_ratio:.2f} 倍")
        if best_ratio >= 2.5:
            print("   建议：就用它做存在检测的判据，阈值设为基线的 1.8~2.2 倍")
        elif best_ratio >= 1.6:
            print("   建议：可用，但需要配合平滑和较长的判决窗口")
        else:
            print("   ⚠️ 都不够好 → 先检查物理布局：两块板应相距 2~3 米，人要在连线上")


if __name__ == "__main__":
    main()
