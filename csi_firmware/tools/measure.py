# -*- coding: utf-8 -*-
"""
CSI 链路质量测量
用法: python measure.py [COM12] [秒数]

输出：采样率、RSSI、帧长分布、帧间隔抖动、设备 STAT
"""
import sys
import time
from collections import Counter

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import serial

PORT = sys.argv[1] if len(sys.argv) > 1 else "COM12"
SECS = float(sys.argv[2]) if len(sys.argv) > 2 else 20.0
BAUD = 921600


def main():
    print(f"测量 {PORT} @ {BAUD}，{SECS:.0f} 秒 ...\n")

    ser = serial.Serial(PORT, BAUD, timeout=0.2)
    ser.setRTS(False)      # 必须先放 RTS
    ser.setDTR(False)      # 再放 DTR
    try:
        ser.reset_input_buffer()
    except Exception:
        pass

    t0 = time.time()
    buf = bytearray()
    times = []
    rssi_list = []
    lens = Counter()
    stats = []

    while time.time() - t0 < SECS:
        chunk = ser.read(16384)
        if not chunk:
            continue
        buf.extend(chunk)
        while b"\n" in buf:
            i = buf.index(b"\n")
            raw = bytes(buf[:i])
            del buf[:i + 1]
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line:
                continue
            if line.startswith("STAT,"):
                stats.append(line)
            elif line.startswith("CSI,"):
                parts = line.split(",", 3)
                if len(parts) < 4:
                    continue
                try:
                    rssi = int(parts[1])
                    n = int(parts[2])
                except ValueError:
                    continue
                times.append(time.time() - t0)
                rssi_list.append(rssi)
                lens[n] += 1
    ser.close()

    el = time.time() - t0
    n = len(times)

    print("=" * 56)
    print("链路质量报告")
    print("=" * 56)
    print(f"  时长        : {el:.1f} s")
    print(f"  CSI 帧数    : {n}")
    print(f"  平均采样率  : {n/el:.1f} Hz" if el > 0 else "  平均采样率  : -")

    if n > 1:
        import statistics
        gaps = [(times[i + 1] - times[i]) * 1000.0 for i in range(n - 1)]
        gaps.sort()
        mean_gap = sum(gaps) / len(gaps)
        p50 = gaps[len(gaps) // 2]
        p95 = gaps[int(len(gaps) * 0.95)]
        print(f"  帧间隔均值  : {mean_gap:.1f} ms")
        print(f"  帧间隔 P50  : {p50:.1f} ms")
        print(f"  帧间隔 P95  : {p95:.1f} ms   ← 越小越稳")
        print(f"  抖动(标准差): {statistics.pstdev(gaps):.1f} ms")

    if rssi_list:
        print(f"  RSSI        : 均值 {sum(rssi_list)/len(rssi_list):.1f} dBm，"
              f"范围 [{min(rssi_list)}, {max(rssi_list)}]")

    print(f"  帧长分布    : {dict(lens)}")

    if stats:
        print("\n  设备 STAT:")
        for s in stats:
            print("    " + s)

    print()
    print("=" * 56)
    if n == 0:
        print("❌ 没有数据")
    else:
        hz = n / el if el > 0 else 0
        if hz >= 150:
            print(f"✅ 采样率 {hz:.1f} Hz —— 优秀")
        elif hz >= 90:
            print(f"✅ 采样率 {hz:.1f} Hz —— 达到项目目标(≥90Hz)")
        elif hz >= 40:
            print(f"⚠️  采样率 {hz:.1f} Hz —— 可用，做动作识别够用")
        else:
            print(f"❌ 采样率 {hz:.1f} Hz —— 太低")
        if rssi_list:
            r = sum(rssi_list) / len(rssi_list)
            if r > -20:
                print(f"⚠️  RSSI {r:.0f} dBm 仍然太强，再拉开一点")
            elif r < -70:
                print(f"⚠️  RSSI {r:.0f} dBm 太弱，靠近一点")
            else:
                print(f"✅ RSSI {r:.0f} dBm —— 理想区间")


if __name__ == "__main__":
    main()
