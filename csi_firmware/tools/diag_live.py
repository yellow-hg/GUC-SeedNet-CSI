# -*- coding: utf-8 -*-
r"""
实时反馈诊断 —— 你挥手，屏幕上的数字必须立刻变化

用法:
    python diag_live.py --port COM12

特点:
    · 每 0.2 秒刷新一次，肉眼能看到跳变
    · 同时显示 RSSI、幅度、时间 std、运动能量
    · 底部有历史曲线（最近 120 次采样）
    · 自动记录到 log，事后可分析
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

SPARK = " ▁▂▃▄▅▆▇█"


def bar(v, lo, hi, width=24):
    t = (v - lo) / (hi - lo + 1e-9)
    t = max(0.0, min(1.0, t))
    n = int(t * width)
    return "█" * n + "·" * (width - n)


def spark(vals, vmin=None, vmax=None, width=70):
    if not vals:
        return ""
    v = list(vals)[-width:]
    lo = vmin if vmin is not None else min(v)
    hi = vmax if vmax is not None else max(v)
    if hi - lo < 1e-9:
        hi = lo + 1e-9
    out = []
    for x in v:
        t = (x - lo) / (hi - lo)
        t = max(0.0, min(1.0, t))
        out.append(SPARK[int(t * (len(SPARK) - 1))])
    return "".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM12")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--fs", type=float, default=200)
    ap.add_argument("--win", type=float, default=0.4,
                    help="统计窗口（秒），越小越灵敏")
    ap.add_argument("--save", default="raw/diag_live.csv")
    args = ap.parse_args()

    try:
        ser = serial.Serial(args.port, args.baud, timeout=0.2)
        ser.setRTS(False)
        ser.setDTR(False)
    except Exception as e:
        print(f"打不开串口: {e}")
        return

    need = max(20, int(args.fs * args.win))
    buf = deque(maxlen=need * 6)
    hist_std = deque(maxlen=600)
    hist_dif = deque(maxlen=600)
    hist_rssi = deque(maxlen=600)
    hist_amp = deque(maxlen=600)

    # 运行统计（用于给"现在是不是偏高"提供参照）
    run_std = deque(maxlen=1200)
    run_dif = deque(maxlen=1200)

    log = []
    t0 = time.time()
    nxt = 0.0
    rssi_now = 0

    print("=" * 78)
    print("实时反馈诊断   —— 现在就在板子中间挥手！")
    print("=" * 78)
    print("看下面哪个数字会跟着你动。全部不动 = 信号真的没响应。")
    print("按 Ctrl+C 结束\n")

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
            rssi_now = rssi
            buf.append(amp)

            el = time.time() - t0
            if el < nxt:
                continue
            nxt = el + 0.2
            if len(buf) < need:
                continue

            A = np.array(list(buf)[-need:])
            tstd = float(A.std(axis=0).mean())      # 时间域 std
            dif = float(np.sqrt(np.mean(np.diff(A, axis=0) ** 2)))
            am = float(A.mean())

            hist_std.append(tstd)
            hist_dif.append(dif)
            hist_rssi.append(rssi_now)
            hist_amp.append(am)
            run_std.append(tstd)
            run_dif.append(dif)
            log.append((el, rssi_now, am, tstd, dif))

            # 参照区间：用运行以来的 5%~95% 分位
            if len(run_std) > 10:
                lo_s, hi_s = np.percentile(run_std, [5, 95])
                lo_d, hi_d = np.percentile(run_dif, [5, 95])
            else:
                lo_s, hi_s = 0, 1
                lo_d, hi_d = 0, 1
            if hi_s - lo_s < 1e-6:
                hi_s = lo_s + 1.0
            if hi_d - lo_d < 1e-6:
                hi_d = lo_d + 1.0

            sys.stdout.write("\r" + " " * 76 + "\r")
            sys.stdout.write(
                f"[{el:5.1f}s] RSSI {rssi_now:>4}  幅度 {am:>5.2f}  "
                f"std {tstd:>5.3f} |{bar(tstd, lo_s, hi_s, 18)}|  "
                f"dif {dif:>5.2f} |{bar(dif, lo_d, hi_d, 14)}|")
            sys.stdout.flush()

            # 每 2 秒打一行历史
            if int(el * 10) % 20 == 0:
                sys.stdout.write("\n")
                sys.stdout.write(f"   std 历史: {spark(hist_std)}\n")
                sys.stdout.write(f"   dif 历史: {spark(hist_dif)}\n")
                sys.stdout.write(f"   RSSI历史: {spark(hist_rssi)}\n")

    except KeyboardInterrupt:
        pass
    finally:
        try:
            ser.close()
        except Exception:
            pass

    print("\n\n" + "=" * 78)
    print("汇总")
    print("=" * 78)

    if log:
        import os
        os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
        with open(args.save, "w", encoding="utf-8") as f:
            f.write("t,rssi,amp,std,dif\n")
            for row in log:
                f.write(",".join(f"{v:.4f}" if i else f"{v:.2f}"
                                 for i, v in enumerate(row)) + "\n")

        arr = np.array(log)
        for i, name in enumerate(["RSSI", "幅度", "std", "dif"]):
            v = arr[:, i + 1]
            print(f"  {name:<6} 均值 {v.mean():>8.3f}   "
                  f"最低 {v.min():>8.3f}   最高 {v.max():>8.3f}   "
                  f"最大/最小 = {v.max()/max(abs(v.min()),1e-9):>6.2f}×")

        print()
        if len(hist_std) > 4:
            print(f"  std 曲线: {spark(hist_std, width=100)}")
            print(f"  dif 曲线: {spark(hist_dif, width=100)}")
        print(f"\n  日志已保存: {args.save}")
        print("  把这个文件发我，我可以用它精确分析响应情况。")

    print("=" * 78)


if __name__ == "__main__":
    main()
