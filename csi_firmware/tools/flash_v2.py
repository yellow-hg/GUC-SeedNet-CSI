# -*- coding: utf-8 -*-
"""
烧录 V2 固件：RX(AP) -> COM12，TX(STA) -> COM9，然后抓 RX 输出
"""
import subprocess
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
import serial

IDF_PY = r"E:\Espressif\python_env\idf5.5_py3.11_env\Scripts\python.exe"
ESPTOOL = r"E:\Espressif\frameworks\esp-idf-v5.5.6\components\esptool_py\esptool\esptool.py"

RX_PORT, RX_PROJ, RX_BIN = "COM12", r"F:\newwork\csi_firmware\csi_rx\build", "csi_rx.bin"
TX_PORT, TX_PROJ, TX_BIN = "COM9", r"F:\newwork\csi_firmware\csi_tx\build", "csi_tx.bin"


def flash(port, build_dir, app_bin):
    cmd = [
        IDF_PY, ESPTOOL,
        "-p", port, "-b", "460800",
        "--before=default_reset", "--after=hard_reset",
        "write_flash",
        "--flash_mode", "dio", "--flash_freq", "80m", "--flash_size", "4MB",
        "0x0", r"bootloader\bootloader.bin",
        "0x8000", r"partition_table\partition-table.bin",
        "0x10000", app_bin,
    ]
    print(f"--- 烧录 {app_bin} -> {port} ---")
    r = subprocess.run(cmd, cwd=build_dir, capture_output=True, text=True, timeout=240)
    out = (r.stdout or "") + (r.stderr or "")
    tail = [l for l in out.splitlines() if l.strip()][-6:]
    for l in tail:
        print("   " + l)
    return r.returncode


def watch(port, baud, secs):
    print(f"\n--- 监听 {port} @ {baud} 共 {secs}s ---")
    ser = serial.Serial(port, baud, timeout=0.2)
    ser.setRTS(False)
    ser.setDTR(False)
    try:
        ser.reset_input_buffer()
    except Exception:
        pass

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
            if not line or line.startswith("\x00"):
                continue
            key = line.split(",")[0][:12]
            counts[key] = counts.get(key, 0) + 1
            if key == "CSI":
                csi_n += 1
                if first_csi is None:
                    first_csi = line
                if csi_n <= 2:
                    print(f"  [CSI#{csi_n}] {line[:95]}")
            else:
                print(f"  [{key}] {line[:110]}")
    ser.close()

    el = time.time() - t0
    print(f"\n  结果: {csi_n} 帧 / {el:.1f}s = {csi_n/el:.1f} Hz")
    print(f"  行统计: {counts}")
    return csi_n


if __name__ == "__main__":
    print("=" * 60)
    print("烧录 V2 固件")
    print("=" * 60)

    rc1 = flash(RX_PORT, RX_PROJ, RX_BIN)
    print(f"RX 烧录返回码: {rc1}\n")
    time.sleep(1.0)

    rc2 = flash(TX_PORT, TX_PROJ, TX_BIN)
    print(f"TX 烧录返回码: {rc2}\n")
    time.sleep(2.0)

    n = watch(RX_PORT, 921600, 30)

    print()
    if n > 100:
        print("✅ 成功！CSI 数据在正常输出")
    elif n > 0:
        print(f"⚠️  有数据但很少（{n} 帧），可能 TX 还没连上")
    else:
        print("❌ 仍然没有 CSI 数据")
