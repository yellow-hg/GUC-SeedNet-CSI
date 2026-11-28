# -*- coding: utf-8 -*-
r"""
守望 · 软硬件自检

一次性检查：串口 / 数据流 / 帧格式 / 相位 / 存盘往返 / 特征提取 / 文件齐备
用法: python selftest.py
"""
import os
import sys
import time
from collections import deque

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import serial
from csi_io import parse_csi_line, load_csi_csv

RESULTS = []


def chk(name, ok, detail=""):
    RESULTS.append((name, ok, detail))
    mark = "PASS" if ok else "FAIL"
    print(f"  [{mark}] {name:<26} {detail}")
    return ok


def main():
    print("=" * 72)
    print("守望 · 软硬件自检")
    print("=" * 72)
    print(f"时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    # ---------- 1. 串口 ----------
    print("[1] 硬件：串口")
    ports = []
    try:
        from serial.tools import list_ports
        ports = [p.device for p in list_ports.comports()]
    except Exception:
        pass
    chk("COM12 (RX) 在线", "COM12" in ports, f"共 {len(ports)} 个串口")
    chk("COM9  (TX) 在线", "COM9" in ports, "")

    # ---------- 2. 数据流 ----------
    print("\n[2] 硬件：数据流（3 秒）")
    buf = deque(maxlen=2000)
    n_lines = 0
    n_frames = 0
    lens = []
    rssis = []
    t0 = time.time()
    try:
        ser = serial.Serial("COM12", 921600, timeout=0.2)
        ser.setRTS(False)
        ser.setDTR(False)
    except Exception as e:
        chk("打开 COM12", False, str(e))
        return summary()

    while time.time() - t0 < 3.0:
        line = ser.readline().decode("utf-8", errors="ignore").strip()
        if not line:
            continue
        n_lines += 1
        p = parse_csi_line(line)
        if p is None:
            continue
        rssi, iq = p
        n_frames += 1
        lens.append(iq.size)
        rssis.append(rssi)
        buf.append((rssi, iq))
    try:
        ser.close()
    except Exception:
        pass

    dur = time.time() - t0
    fps = n_frames / dur
    chk("收到数据帧", n_frames > 100, f"{n_frames} 帧 / {dur:.1f} 秒")
    chk("采样率 ≥180 Hz", fps >= 180, f"{fps:.1f} Hz")
    if lens:
        all128 = all(x == 128 for x in lens)
        chk("帧长全 128 字节", all128, f"唯一值 {sorted(set(lens))}")
    if rssis:
        r_m = float(np.mean(rssis))
        chk("RSSI 在 -65~-35", -65 <= r_m <= -35, f"{r_m:.1f} dBm")

    # ---------- 3. 相位 ----------
    print("\n[3] 软件：I/Q 与相位")
    if buf:
        rssi, iq = buf[-1]
        a = iq.astype(np.float32).reshape(-1, 2)
        amp = np.sqrt(a[:, 0] ** 2 + a[:, 1] ** 2)
        ph = np.arctan2(a[:, 0], a[:, 1])
        chk("子载波数 = 64", len(amp) == 64, f"实际 {len(amp)}")
        chk("相位可提取", ph.size == 64 and np.isfinite(ph).all(),
            f"范围 [{ph.min():.2f}, {ph.max():.2f}]")
        chk("幅度非全零", float(amp.max()) > 1.0, f"最大 {amp.max():.1f}")

    # ---------- 4. 特征提取 ----------
    print("\n[4] 软件：特征提取（dsp 模块）")
    try:
        from dsp import motion_features, coherence_gate, hampel, breathing_rate
        A = np.array([np.sqrt(x[1].astype(np.float32).reshape(-1, 2)[:, 0] ** 2
                             + x[1].astype(np.float32).reshape(-1, 2)[:, 1] ** 2)
                      for x in list(buf)[-200:]])
        f = motion_features(A)
        chk("motion_features 可算", f["time_std"] > 0,
            f"time_std={f['time_std']:.3f} dif={f['frame_dif']:.3f}")
        ok, why = coherence_gate([x[0] for x in buf], fps)
        chk("coherence_gate 可用", True, f"{'通过' if ok else '拒绝:' + why}")
        y = hampel(np.array([1, 2, 3, 99, 5, 6, 7], dtype=float))
        chk("hampel 去尖峰", abs(y[3] - 3) < 10, f"99 → {y[3]:.1f}")
        sig = np.sin(2 * np.pi * 0.25 * np.arange(0, 60, 0.01))
        bpm, q = breathing_rate(sig, 100.0)
        chk("breathing_rate 可用", bpm is not None and abs(bpm - 15) < 3,
            f"{bpm:.1f} BPM" if bpm else "无效")
    except Exception as e:
        chk("dsp 模块", False, str(e))

    # ---------- 5. 存盘往返 ----------
    print("\n[5] 软件：存盘与读取往返")
    try:
        import csv
        test_path = "raw/_selftest.csv"
        rows = []
        for i, (rssi, iq) in enumerate(list(buf)[-100:]):
            v = np.zeros(128, dtype=np.int32)
            n = min(iq.size, 128)
            v[:n] = iq[:n]
            rows.append([i, f"{i*0.005:.3f}", rssi, 64] + v.tolist())
        with open(test_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(rows)
        ts, r, amp2, ph2 = load_csi_csv(test_path, want_phase=True)
        chk("写入 → 读取", len(ts) == 100, f"{len(ts)} 行")
        chk("幅度矩阵形状", amp2.shape == (100, 64), f"{amp2.shape}")
        chk("相位可读回", ph2 is not None and ph2.shape == (100, 64), "")
        os.remove(test_path)
    except Exception as e:
        chk("存盘往返", False, str(e))

    # ---------- 6. 文件齐备 ----------
    print("\n[6] 采集准备：文件齐备")
    files = [
        ("采集界面", "collect_gui.py"),
        ("采集脚本", "collect.py"),
        ("校准工具", "calibrate.py"),
        ("数据读取", "csi_io.py"),
        ("信号处理", "dsp.py"),
        ("空房间基准", "raw/baseline_empty.json"),
    ]
    for name, path in files:
        chk(name, os.path.exists(path), path)

    summary()


def summary():
    print("\n" + "=" * 72)
    n = len(RESULTS)
    passed = sum(1 for _, ok, _ in RESULTS if ok)
    failed = [(name, d) for name, ok, d in RESULTS if not ok]
    print(f"结果: {passed}/{n} 通过")
    if failed:
        print("\n未通过项：")
        for name, d in failed:
            print(f"  - {name}  {d}")
        print("\n请先解决上面这些问题，再开始采集。")
    else:
        print("\n✅ 全部通过 —— 可以开始采集")
    print("=" * 72)


if __name__ == "__main__":
    main()
