# -*- coding: utf-8 -*-
"""烧录 TX（关闭 AMPDU 版）到 COM9，然后测量 RX 的 CSI 采样率与帧长分布"""
import subprocess
import sys
import time
from collections import Counter

sys.stdout.reconfigure(encoding="utf-8")
import serial

IDF_PY = r"E:\Espressif\python_env\idf5.5_py3.11_env\Scripts\python.exe"
ESPTOOL = r"E:\Espressif\frameworks\esp-idf-v5.5.6\components\esptool_py\esptool\esptool.py"
TX_BUILD = r"F:\newwork\csi_firmware\csi_tx\build"


def flash_tx():
    cmd = [
        IDF_PY, ESPTOOL, "-p", "COM9", "-b", "460800",
        "--before=default_reset", "--after=hard_reset",
        "write_flash", "--flash_mode", "dio", "--flash_freq", "80m",
        "--flash_size", "4MB",
        "0x0", r"bootloader\bootloader.bin",
        "0x8000", r"partition_table\partition-table.bin",
        "0x10000", "csi_tx.bin",
    ]
    print("烧录 TX -> COM9 ...")
    r = subprocess.run(cmd, cwd=TX_BUILD, capture_output=True, text=True, timeout=240)
    out = ((r.stdout or "") + (r.stderr or ""))
    for l in [x for x in out.splitlines() if x.strip()][-5:]:
        print("  " + l)
    return r.returncode


def measure(port="COM12", baud=921600, secs=20):
    print(f"\n测量 {port} @ {baud} 共 {secs}s ...")
    ser = serial.Serial(port, baud, timeout=0.2)
    ser.setRTS(False)
    ser.setDTR(False)
    try:
        ser.reset_input_buffer()
    except Exception:
        pass

    t0 = time.time()
    csi_n = 0
    rssi_list = []
    lens = Counter()
    stats = []
    buf = bytearray()

    while time.time() - t0 < secs:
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
                csi_n += 1
                rssi_list.append(rssi)
                lens[n] += 1
    ser.close()

    el = time.time() - t0
    print()
    print("=" * 52)
    print(f"时长 {el:.1f}s")
    print(f"CSI 帧数 {csi_n}  →  {csi_n/el:.1f} Hz")
    if rssi_list:
        print(f"RSSI 均值 {sum(rssi_list)/len(rssi_list):.1f} dBm，"
              f"范围 [{min(rssi_list)}, {max(rssi_list)}]")
    print(f"帧长分布: {dict(lens)}")
    if stats:
        print("设备 STAT:")
        for s in stats:
            print("  " + s)
    return csi_n / el if el > 0 else 0


if __name__ == "__main__":
    rc = flash_tx()
    print(f"返回码 {rc}")
    if rc == 0:
        time.sleep(3.0)
        hz = measure(secs=20)
        print()
        if hz > 150:
            print(f"✅ 采样率 {hz:.1f} Hz，达到目标")
        elif hz > 80:
            print(f"👍 采样率 {hz:.1f} Hz，明显改善，可用")
        elif hz > 30:
            print(f"⚠️  采样率 {hz:.1f} Hz，仍偏低但可用")
        else:
            print(f"❌ 采样率 {hz:.1f} Hz，太低")
