# -*- coding: utf-8 -*-
r"""
存在检测诊断：实时打印统计量，用来看"挥手"到底产生多大变化

用法:
    python diag_presence.py --port COM12 --seconds 30

输出示例:
  时间   std    dif   subdisp   p2p   RSSI  帧
   1.0   4.85  0.92    1.31    6.2   -38   400
   ...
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM12")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--fs", type=float, default=200)
    args = ap.parse_args()

    try:
        ser = serial.Serial(args.port, args.baud, timeout=0.2)
        ser.setRTS(False)
        ser.setDTR(False)
    except Exception as e:
        print(f"打不开串口: {e}")
        return

    need = int(args.fs * 2.0)
    buf = deque(maxlen=need * 3)
    t0 = time.time()
    n_frames = 0
    nxt = 0.0

    print("=" * 74)
    print("存在检测诊断")
    print("=" * 74)
    print("现在请在两块板中间【<不停地挥手>】，观察 std 和 dif 怎么变")
    print()
    print(f"{'时间':>6}{'std':>9}{'dif':>9}{'subdisp':>9}{'p2p':>9}"
          f"{'微弱度':>9}{'RSSI':>7}{'帧数':>7}")
    print("-" * 74)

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
            n_frames += 1

            now = time.time() - t0
            if now >= args.seconds:
                break
            if now < nxt:
                continue
            nxt = now + 1.0
            if len(buf) < need:
                continue

            arr = list(buf)[-need:]
            A = np.array([x[2] for x in arr])

            std_all = float(A.std())
            dif = float(np.sqrt(np.mean(np.diff(A, axis=0) ** 2)))
            subdisp = float(A.std(axis=0).std())
            p2p = float(A.max() - A.min())

            # 微弱度：隔 10 帧的差分（对慢动作更敏感）
            if len(A) > 20:
                slow = float(np.sqrt(np.mean((A[10:] - A[:-10]) ** 2)))
            else:
                slow = 0.0

            rssi_m = int(np.mean([x[1] for x in arr]))
            print(f"{now:>6.1f}{std_all:>9.3f}{dif:>9.3f}{subdisp:>9.3f}"
                  f"{p2p:>9.2f}{slow:>9.4f}{rssi_m:>7}{len(A):>7}")

    except KeyboardInterrupt:
        pass
    finally:
        try:
            ser.close()
        except Exception:
            pass

    print("\n" + "=" * 74)
    print("判读方法：")
    print("  · 静止不动时 std / dif 是多少？")
    print("  · 挥手时 std / dif 涨到多少？")
    print("  · 两者差 3 倍以上，才好设阈值")
    print("=" * 74)


if __name__ == "__main__":
    main()
