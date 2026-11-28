# -*- coding: utf-8 -*-
"""
用 esptool 烧录 RX 固件，然后立刻抓启动日志
烧录参数与 idf.py 生成的 flash_args 保持一致
"""
import os
import subprocess
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
import serial

IDF_PY = r"E:\Espressif\python_env\idf5.5_py3.11_env\Scripts\python.exe"
ESPTOOL = r"E:\Espressif\frameworks\esp-idf-v5.5.6\components\esptool_py\esptool\esptool.py"
BUILD = r"F:\newwork\csi_firmware\csi_rx\build"
PORT = "COM12"


def flash():
    cmd = [
        IDF_PY, ESPTOOL,
        "-p", PORT, "-b", "115200",
        "--before=default_reset", "--after=hard_reset",
        "write_flash",
        "--flash_mode", "dio",
        "--flash_freq", "80m",
        "--flash_size", "4MB",
        "0x0", r"bootloader\bootloader.bin",
        "0x8000", r"partition_table\partition-table.bin",
        "0x10000", r"csi_rx.bin",
    ]
    print("烧录中 ...")
    r = subprocess.run(cmd, cwd=BUILD, capture_output=True, text=True, timeout=180)
    out = (r.stdout or "") + (r.stderr or "")
    for line in out.splitlines()[-12:]:
        print("  " + line)
    return r.returncode


def watch(secs=25):
    print(f"\n抓取 {PORT} @ 921600 共 {secs:.0f} 秒 ...\n")
    ser = serial.Serial(PORT, 921600, timeout=0.2)
    ser.setRTS(False)
    ser.setDTR(False)
    ser.reset_input_buffer()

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
    el = time.time() - t0
    print()
    print("=" * 52)
    print(f"时长 {el:.1f}s   CSI {csi_n} 帧   {csi_n/el:.1f} Hz")
    print(f"行统计: {counts}")
    if first_csi:
        print(f"首帧: {first_csi[:100]}")
    return csi_n


if __name__ == "__main__":
    rc = flash()
    print(f"esptool 返回码: {rc}")
    if rc != 0:
        print("烧录失败，停止")
        sys.exit(1)
    time.sleep(0.2)
    watch(25)
