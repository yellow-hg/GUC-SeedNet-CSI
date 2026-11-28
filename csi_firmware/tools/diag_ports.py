# -*- coding: utf-8 -*-
"""双端口电信道诊断：看 TX / RX 实际在输出什么"""
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")

import serial
from serial.tools import list_ports


def describe(port):
    for p in list_ports.comports():
        if p.device == port:
            return f"{p.description} | {p.hwid}"
    return "(未找到描述)"


def probe(port, baud, seconds=3.0, reset=False):
    print(f"\n{'='*60}")
    print(f"探测 {port} @ {baud}  ({seconds:.0f}s)")
    print(f"  设备: {describe(port)}")
    print(f"{'='*60}")

    try:
        ser = serial.Serial(port, baud, timeout=0.2)
    except Exception as e:
        print(f"  [打开失败] {e}")
        return None

    try:
        # 关键：释放自动复位线
        ser.setDTR(False)
        ser.setRTS(False)

        if reset:
            # 手动复位：拉低 EN 再放开
            print("  执行硬件复位脉冲 ...")
            ser.setDTR(True)
            time.sleep(0.15)
            ser.setDTR(False)
            time.sleep(0.3)

        ser.reset_input_buffer()

        t0 = time.time()
        buf = bytearray()
        lines = []

        while time.time() - t0 < seconds:
            chunk = ser.read(4096)
            if chunk:
                buf.extend(chunk)
                while b"\n" in buf:
                    idx = buf.index(b"\n")
                    raw = bytes(buf[:idx])
                    del buf[:idx + 1]
                    try:
                        lines.append(raw.decode("utf-8", errors="ignore").strip())
                    except Exception:
                        lines.append("")

        print(f"  收到 {len(buf)} 字节（未成行）+ {len(lines)} 行")
        if lines:
            print("  前 6 行:")
            for s in lines[:6]:
                print(f"    | {s[:110]}")
        if buf:
            print(f"  残留字节 hex: {buf[:80].hex()}")

        return lines, bytes(buf)
    finally:
        try:
            ser.close()
        except Exception:
            pass


def classify(lines):
    if not lines:
        return "空"
    prefixes = {}
    for s in lines:
        if not s:
            continue
        key = s.split(",")[0][:14]
        prefixes[key] = prefixes.get(key, 0) + 1
    return prefixes


def main():
    print("=" * 60)
    print("WiFi CSI 双端口诊断")
    print("=" * 60)
    print("\n当前串口:")
    for p in list_ports.comports():
        print(f"  {p.device:<8} {p.description}")

    # 1) COM9 发射端 @ 115200
    r = probe("COM9", 115200, 3.0)
    if r:
        lines, rest = r
        print(f"  行类型统计: {classify(lines)}")

    # 2) COM12 接收端 @ 921600
    r = probe("COM12", 921600, 4.0)
    if r:
        lines, rest = r
        print(f"  行类型统计: {classify(lines)}")

    # 3) COM12 再来一次，带复位
    print("\n>>> 下面给 COM12 发一次硬件复位，然后再读 5 秒")
    r = probe("COM12", 921600, 5.0, reset=True)
    if r:
        lines, rest = r
        print(f"  行类型统计: {classify(lines)}")
        csi = [s for s in lines if s.startswith("CSI,")]
        print(f"  CSI 行数: {len(csi)}")
        if csi:
            print(f"  第一条: {csi[0][:120]}")


if __name__ == "__main__":
    main()
