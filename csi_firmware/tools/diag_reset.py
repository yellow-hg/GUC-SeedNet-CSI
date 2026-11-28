# -*- coding: utf-8 -*-
"""
CH343 自动复位时序穷举测试
目标：找到能让 ESP32-S3 正常启动（而不是停在下载模式）的 DTR/RTS 组合
"""
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")

import serial

PORT = "COM12"
PORT_TX = "COM9"


def try_seq(port, baud, name, steps, read_sec=2.0):
    """
    steps: [(dtr, rts, sleep_s), ...]
    返回 (bytes_received, decoded_text)
    """
    try:
        ser = serial.Serial(port, baud, timeout=0.1)
    except Exception as e:
        return None, f"打开失败: {e}"

    try:
        # 先进中性状态
        try:
            ser.setDTR(False)
            ser.setRTS(False)
        except Exception:
            pass
        time.sleep(0.05)

        for dtr, rts, wait in steps:
            try:
                ser.setDTR(dtr)
                ser.setRTS(rts)
            except Exception:
                pass
            time.sleep(wait)

        ser.reset_input_buffer()
        t0 = time.time()
        buf = bytearray()
        while time.time() - t0 < read_sec:
            chunk = ser.read(2048)
            if chunk:
                buf.extend(chunk)
        text = bytes(buf).decode("utf-8", errors="ignore")
        return bytes(buf), text
    finally:
        try:
            # 离开前恢复中性
            ser.setDTR(False)
            ser.setRTS(False)
        except Exception:
            pass
        try:
            ser.close()
        except Exception:
            pass


def show(name, n, text):
    print(f"\n--- {name} ---")
    if n is None:
        print(f"  {text}")
        return 0
    print(f"  收到 {len(n)} 字节")
    if len(n) == 0:
        return 0
    # 显示前 400 字符，把不可打印的转成 '.'
    printable = "".join(c if c.isprintable() or c in "\r\n" else "." for c in text[:500])
    print("  内容:")
    for line in printable.splitlines()[:8]:
        if line.strip():
            print(f"    | {line[:100]}")
    return len(n)


# 各种候选复位序列：(DTR, RTS, 保持秒)
SEQUENCES = [
    ("不干预（全 False）", []),
    ("DTR 拉高再放开", [(True, False, 0.15), (False, False, 0.30)]),
    ("RTS 拉高再放开", [(False, True, 0.15), (False, False, 0.30)]),
    ("DTR+RTS 都拉高再放开", [(True, True, 0.15), (False, False, 0.30)]),
    ("DTR高 RTS低 -> 全低", [(True, False, 0.12), (False, False, 0.05)]),
    ("DTR低 RTS高 -> 全低", [(False, True, 0.12), (False, False, 0.05)]),
    ("esptool 经典复位", [(False, False, 0.10), (True, True, 0.05), (False, False, 0.30)]),
    ("硬复位(仅 EN)", [(False, True, 0.12), (False, False, 0.30)]),
    ("先全高再全低", [(True, True, 0.20), (False, False, 0.40)]),
]


def main():
    print("=" * 64)
    print("CH343 复位时序穷举 —— 目标端口", PORT)
    print("=" * 64)

    results = {}

    for baud in (115200, 921600):
        print(f"\n{'#'*64}")
        print(f"# 波特率 {baud}")
        print(f"{'#'*64}")
        for name, steps in SEQUENCES:
            n, text = try_seq(PORT, baud, name, steps, read_sec=2.0)
            got = show(f"[{baud}] {name}", n, text)
            results[(baud, name)] = got
            time.sleep(0.3)

    print("\n" + "=" * 64)
    print("汇总（收到字节数 > 0 的才算有效）")
    print("=" * 64)
    hits = [(k, v) for k, v in results.items() if v]
    if not hits:
        print("  ❌ 所有组合都没有收到任何字节")
        print()
        print("  这说明问题不在 DTR/RTS 时序，而在：")
        print("    - 板子没有实际运行（电源 / 固件损坏 / 芯片异常）")
        print("    - 或者串口线只供电不传数据（但能打开端口说明驱动在）")
        print()
        print("  建议：手动按一下板子上的 RST 键，再跑一次本脚本")
    else:
        for (baud, name), v in hits:
            print(f"  ✅ [{baud}] {name:<28} 收到 {v} 字节")


if __name__ == "__main__":
    main()
