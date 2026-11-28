# -*- coding: utf-8 -*-
"""
复位指定板子并抓取完整启动日志
用法: python reset_watch.py COM12 921600 25
"""
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
import serial


def reset_and_watch(port, baud, secs):
    print(f"打开 {port} @ {baud}")
    ser = serial.Serial(port, baud, timeout=0.2)

    # 序列①：先把 IO0(RTS) 抬高，再给 EN(DTR) 一个复位脉冲
    print("  执行复位脉冲 ...")
    try:
        ser.setDTR(True)     # EN 拉低（复位）
    except Exception:
        pass
    time.sleep(0.05)
    try:
        ser.setRTS(False)    # IO0 抬高（正常启动模式）
    except Exception:
        pass
    time.sleep(0.05)
    try:
        ser.setDTR(False)    # EN 抬高 → 启动
    except Exception:
        pass
    time.sleep(0.05)
    try:
        ser.setRTS(False)
    except Exception:
        pass

    time.sleep(0.3)
    ser.reset_input_buffer()

    print(f"  开始抓取 {secs:.0f} 秒 ...\n")

    t0 = time.time()
    counts = {}
    csi_n = 0
    buf = bytearray()
    first_csi = None

    while time.time() - t0 < secs:
        chunk = ser.read(8192)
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
            key = line.split(",")[0][:12]
            counts[key] = counts.get(key, 0) + 1
            if key == "CSI":
                csi_n += 1
                if first_csi is None:
                    first_csi = line
                if csi_n <= 2:
                    print(f"  [CSI#{csi_n}] {line[:100]}")
            else:
                print(f"  [{key}] {line[:110]}")

    ser.close()

    elapsed = time.time() - t0
    print()
    print("=" * 52)
    print(f"时长 {elapsed:.1f}s")
    print(f"CSI 帧数 {csi_n}，平均 {csi_n/elapsed:.1f} Hz")
    print(f"行类型统计: {counts}")
    if first_csi:
        print(f"首帧: {first_csi[:100]}")


if __name__ == "__main__":
    port = sys.argv[1] if len(sys.argv) > 1 else "COM12"
    baud = int(sys.argv[2]) if len(sys.argv) > 2 else 921600
    secs = float(sys.argv[3]) if len(sys.argv) > 3 else 25.0
    reset_and_watch(port, baud, secs)
