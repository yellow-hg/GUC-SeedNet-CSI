# -*- coding: utf-8 -*-
"""
用正确方式打开串口（DTR/RTS 都放开，不脉冲）并输出完整日志
用法: python watch.py COM12 921600 20
"""
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
import serial


def main():
    port = sys.argv[1] if len(sys.argv) > 1 else "COM12"
    baud = int(sys.argv[2]) if len(sys.argv) > 2 else 921600
    secs = float(sys.argv[3]) if len(sys.argv) > 3 else 20.0

    print(f"打开 {port} @ {baud}，监听 {secs:.0f} 秒 ...")

    ser = serial.Serial(port, baud, timeout=0.2)
    # 关键：两根控制线都放开，不做任何脉冲
    ser.setRTS(False)
    ser.setDTR(False)
    time.sleep(0.1)
    ser.reset_input_buffer()

    t0 = time.time()
    counts = {}
    csi_n = 0
    last_stat = None
    buf = bytearray()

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
                if csi_n <= 3:
                    print(f"  [CSI#{csi_n}] {line[:110]}")
            elif key == "STAT":
                last_stat = line
                print(f"  [STAT] {line}")
            else:
                print(f"  [{key}] {line[:110]}")

    ser.close()

    print()
    print("=" * 52)
    print(f"总时长 {secs:.0f}s，CSI 帧数 {csi_n}，平均 {csi_n/secs:.1f} Hz")
    print(f"行类型: {counts}")
    if last_stat:
        print(f"最后一条 STAT: {last_stat}")


if __name__ == "__main__":
    main()
