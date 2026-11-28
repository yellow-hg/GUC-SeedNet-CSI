# -*- coding: utf-8 -*-
r"""
几何验证：确认人是否真的在射频路径上

判断依据：
    当人身体挡住 TX→RX 的直射路径时，RSSI 会明显下降（3~10 dB），
    幅度均值和包数也会变化。

用法:
    python diag_geometry.py --port COM12 --seconds 24

动作：前 8 秒站到旁边（不挡），中间 8 秒在板间来回走过，最后 8 秒走开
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

BAR = "█"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM12")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--seconds", type=float, default=24)
    args = ap.parse_args()

    try:
        ser = serial.Serial(args.port, args.baud, timeout=0.2)
        ser.setRTS(False)
        ser.setDTR(False)
    except Exception as e:
        print(f"打不开串口: {e}")
        return

    print("=" * 76)
    print("几何验证 —— 人到底在不在射频路径上")
    print("=" * 76)
    print("动作安排：")
    print("  0~8 秒   : 站到一边，不要挡在两块板之间")
    print("  8~16 秒  : 在两块板之间【来回走过】，反复穿过去")
    print("  16~24 秒 : 走开，站远一点")
    print()
    print(f"{'时间':>6}{'RSSI':>7}{'幅度':>9}{'包数/0.5s':>11}   RSSI 条形")
    print("-" * 76)

    # 累计统计
    seg = {"A": [], "B": [], "C": []}
    t0 = time.time()
    window = deque(maxlen=400)
    nxt = 0.0
    cnt = 0

    try:
        while True:
            line = ser.readline().decode("utf-8", errors="ignore").strip()
            el = time.time() - t0
            if el >= args.seconds:
                break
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
            window.append((rssi, amp))
            cnt += 1

            if el < nxt:
                continue
            nxt = el + 0.5

            if len(window) < 10:
                continue
            r = np.mean([x[0] for x in window])
            am = np.mean([x[1].mean() for x in window])
            n = len(window)
            key = "A" if el < 8 else ("B" if el < 16 else "C")
            seg[key].append((r, am, n))

            # RSSI 条形：-20 到 -70 映射到 0~40 字符
            width = int(max(0, min(40, (-r - 20) / 50 * 40)))
            bar = " " * (40 - width) + BAR * width
            print(f"{el:>6.1f}{r:>7.1f}{am:>9.2f}{n:>11}   |{bar}|")
            window.clear()

    except KeyboardInterrupt:
        pass
    finally:
        try:
            ser.close()
        except Exception:
            pass

    print()
    print("=" * 76)
    print("结果分析")
    print("=" * 76)

    def summ(name, key):
        if not seg[key]:
            print(f"  {name:<12} 无数据")
            return None, None
        rs = np.array([x[0] for x in seg[key]])
        a_s = np.array([x[1] for x in seg[key]])
        print(f"  {name:<12} RSSI {rs.mean():>7.1f} dBm (min {rs.min():.0f}, max {rs.max():.0f})"
              f"   幅度 {a_s.mean():>6.2f}")
        return rs.mean(), a_s.mean()

    rA, aA = summ("不挡（0-8s）", "A")
    rB, aB = summ("挡/穿过（8-16s）", "B")
    rC, aC = summ("走开（16-24s）", "C")

    print()
    if rA is not None and rB is not None:
        d_rssi = rA - rB          # 挡住时 RSSI 应该下降 → rB 更小 → d>0
        print(f"  穿过时 RSSI 变化: {d_rssi:+.2f} dB")
        if d_rssi >= 3:
            print("  ✅ 人体遮挡很明显 —— 几何【正确】，人可以干扰射频路径")
            print("     → 问题在算法灵敏度，继续优化特征")
        elif d_rssi >= 1:
            print("  ⚠️ 有变化但偏弱（1~3 dB）")
            print("     → 板子可能太近，建议拉开到 2~3 米")
        else:
            print("  ❌ 几乎没有变化（<1 dB）—— 几何【有问题】")
            print()
            print("  可能原因（按可能性排序）：")
            print("   1. 两块板相距太近（<1 米），直射路径太强，人体挡住也影响不大")
            print("   2. 人走的位置不在 TX→RX 的直线上（偏到侧面了）")
            print("   3. RX 收到的 CSI 不是来自我们的 TX，而是来自其他 WiFi")
            print("      → 检查：关掉 TX 板，看 RX 还有没有 CSI（应该没有）")

    print("=" * 76)


if __name__ == "__main__":
    main()
