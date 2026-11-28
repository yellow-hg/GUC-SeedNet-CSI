# -*- coding: utf-8 -*-
r"""
存在检测诊断 v2 —— 用正确的时间域指标

v1 的 bug：A.std() 反映的是"子载波之间的幅度差"，不是"随时间的变化"。
v2 改为：
    time_std  : 每个子载波分别算时间标准差，再平均   ← 人对信号的影响
    frame_dif : 相邻帧差分的 RMS                     ← 运动剧烈程度
    mean_amp  : 每帧平均幅度的时序（看它有没有在动）

用法:
    python diag_presence2.py --port COM12 --seconds 30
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


def stats_of(A):
    """A: (T, K) 幅度矩阵"""
    out = {}
    # 时间域：每个子载波各自的时间标准差，再平均
    out["time_std"] = float(A.std(axis=0).mean())
    # 帧间差分
    d = np.diff(A, axis=0)
    out["frame_dif"] = float(np.sqrt(np.mean(d ** 2)))
    # 平均幅度
    m = A.mean(axis=1)
    out["mean_amp"] = float(m.mean())
    out["mean_amp_std"] = float(m.std())
    out["mean_amp_p2p"] = float(m.max() - m.min())
    # 子载波间的离散（这个才是"跨子载波"的东西）
    out["sub_disp"] = float(A.mean(axis=0).std())
    return out


def spark(vals, vmin, vmax, width=40):
    """把一串数字画成字符条"""
    chars = " ▁▂▃▄▅▆▇█"
    out = []
    for v in vals[-width:]:
        t = (v - vmin) / (vmax - vmin + 1e-9)
        t = max(0.0, min(1.0, t))
        out.append(chars[int(t * (len(chars) - 1))])
    return "".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM12")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--fs", type=float, default=200)
    ap.add_argument("--win", type=float, default=1.0,
                    help="统计窗口秒数（默认 1 秒，反应更快）")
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
    t0 = time.time()
    nxt = 0.0
    hist = []          # 历史 time_std，用来画火花线
    rssi_now = 0

    print("=" * 78)
    print("存在检测诊断 v2（时间域指标）")
    print("=" * 78)
    print("请在板子中间【挥手 5 秒 → 停下 5 秒 → 再挥手 5 秒】，反复做")
    print()
    print(f"{'时间':>6}{'time_std':>10}{'frame_dif':>11}"
          f"{'mean_amp':>10}{'amp_std':>9}{'amp_p2p':>9}{'RSSI':>7}")
    print("-" * 78)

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
            amp = np.sqrt(a[:, 0] ** 2 + a[:, 1] ** 2)
            buf.append((time.time(), rssi, amp))
            rssi_now = rssi

            now = time.time() - t0
            if now >= args.seconds:
                break
            if now < nxt:
                continue
            nxt = now + 0.5
            if len(buf) < need:
                continue

            A = np.array([x[2] for x in list(buf)[-need:]])
            s = stats_of(A)
            hist.append(s["time_std"])

            flag = ""
            if len(hist) >= 4:
                recent = np.mean(hist[-2:])
                before = np.mean(hist[-6:-4]) if len(hist) >= 6 else recent
                if before > 0:
                    ratio = recent / before
                    if ratio > 1.8:
                        flag = "  << 变化！"
                    elif ratio < 0.55:
                        flag = "  << 安静下来"

            print(f"{now:>6.1f}{s['time_std']:>10.3f}{s['frame_dif']:>11.3f}"
                  f"{s['mean_amp']:>10.2f}{s['mean_amp_std']:>9.3f}"
                  f"{s['mean_amp_p2p']:>9.2f}{rssi_now:>7}{flag}")

        # 收尾：画趋势
        if hist:
            print()
            print("time_std 趋势（每个字符 = 0.5 秒）:")
            lo, hi = min(hist), max(hist)
            print(f"  [{lo:.2f} ~ {hi:.2f}]  {spark(hist, lo, hi, 60)}")
            print()
            print(f"  最低 {lo:.3f}   最高 {hi:.3f}   比值 {hi/max(lo,1e-6):.2f}×")

    except KeyboardInterrupt:
        pass
    finally:
        try:
            ser.close()
        except Exception:
            pass

    print()
    print("=" * 78)
    print("判读：")
    print("  · time_std 在挥手/停下之间应该有 2 倍以上的差")
    print("  · 如果几乎不变 → 板子距离不对（RSSI 应在 -45 左右，不是 -35）")
    print("=" * 78)


if __name__ == "__main__":
    main()
