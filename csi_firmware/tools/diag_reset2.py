# -*- coding: utf-8 -*-
"""
按正确顺序复位 ESP32-S3：先把 IO0(RTS) 抬高，再给 EN(DTR) 一个脉冲
"""
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
import serial

PORTS = [("COM12", "RX"), ("COM9", "TX")]


def try_sequence(port, baud, name, actions, read_sec=5.0):
    """
    actions: [(what, value, sleep), ...]
      what: 'dtr' | 'rts'
    """
    try:
        ser = serial.Serial(port, baud, timeout=0.1)
    except Exception as e:
        print(f"    [打开失败] {e}")
        return 0, ""

    try:
        # 先进入一个确定状态：两根线都"不激活"
        # 用 try 保护，某些驱动不支持
        for what, value, wait in actions:
            try:
                if what == "dtr":
                    ser.setDTR(value)
                else:
                    ser.setRTS(value)
            except Exception as e:
                print(f"    [设置 {what} 失败] {e}")
            time.sleep(wait)

        ser.reset_input_buffer()
        t0 = time.time()
        buf = bytearray()
        while time.time() - t0 < read_sec:
            chunk = ser.read(4096)
            if chunk:
                buf.extend(chunk)
        return len(buf), bytes(buf).decode("utf-8", errors="ignore")
    finally:
        try:
            ser.close()
        except Exception:
            pass


# 候选序列（动作按顺序执行）
SEQS = [
    ("① RTS先低(DTR先高) → 松开EN", [
        ("dtr", True, 0.02),      # 拉低 EN（复位）
        ("rts", False, 0.05),     # 抬高 IO0（正常启动模式）
        ("dtr", False, 0.05),     # 松开 EN → 正常启动
        ("rts", False, 0.05),
    ]),
    ("② DTR先高 → RTS低 → DTR低", [
        ("rts", False, 0.02),
        ("dtr", True, 0.10),
        ("rts", False, 0.02),
        ("dtr", False, 0.30),
    ]),
    ("③ 只放开不脉冲", [
        ("rts", False, 0.02),
        ("dtr", False, 0.30),
    ]),
    ("④ esptool 经典顺序", [
        ("dtr", False, 0.02),
        ("rts", False, 0.10),     # esptool: _setRTS(True) 即 setRTS(False)
        ("dtr", True, 0.05),
        ("rts", True, 0.05),      # esptool: _setRTS(False) 即 setRTS(True)
        ("dtr", False, 0.30),
    ]),
    ("⑤ 全高再全低（长脉冲）", [
        ("dtr", True, 0.02),
        ("rts", True, 0.20),
        ("dtr", False, 0.02),
        ("rts", False, 0.40),
    ]),
]


def main():
    print("=" * 64)
    print("按正确顺序复位并读取")
    print("=" * 64)

    for port, role in PORTS:
        print(f"\n{'#'*64}")
        print(f"# {port}  ({role})")
        print(f"{'#'*64}")
        for baud in (921600, 115200):
            for name, acts in SEQS:
                n, text = try_sequence(port, baud, name, acts, read_sec=4.0)
                flag = "✅" if n else "  "
                print(f"  {flag} [{baud:>6}] {name:<26} {n} 字节")
                if n:
                    preview = "".join(c if c.isprintable() else "." for c in text[:300])
                    for line in preview.splitlines()[:5]:
                        if line.strip():
                            print(f"         | {line[:100]}")
                time.sleep(0.2)


if __name__ == "__main__":
    main()
