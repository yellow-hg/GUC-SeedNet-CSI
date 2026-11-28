# -*- coding: utf-8 -*-
"""
列出电脑上所有串口，帮助识别哪块板是 TX、哪块是 RX。

用法：
    python list_ports.py
"""
import sys

def main():
    try:
        from serial.tools import list_ports
    except ImportError:
        print("缺少 pyserial，请先执行：")
        print("    pip install -r requirements.txt")
        sys.exit(1)

    ports = list(list_ports.comports())

    if not ports:
        print("没有检测到任何串口。")
        print("请检查：")
        print("  1. 开发板是否插好")
        print("  2. 串口驱动是否安装（CH340 或 CP210x）")
        print("  3. 数据线是否支持数据传输")
        return

    print("=" * 70)
    print(f"{'端口':<10} {'描述':<35} {'硬件ID':<20}")
    print("=" * 70)
    for p in ports:
        desc = (p.description or "")[:34]
        hwid = (p.hwid or "")[:19]
        print(f"{p.device:<10} {desc:<35} {hwid:<20}")
    print("=" * 70)
    print()
    print("提示：两块板通常是 CH340 或 CP210x。")
    print("分不清哪块是 RX：先都烧上固件，打开串口看哪个在刷 'CSI,'。")
    print()
    print("快速测试某个口（Windows 示例）：")
    print(r"    python -c \"import serial; s=serial.Serial('COM5',921600); "
          r"print(s.readline())\"")


if __name__ == "__main__":
    main()
