# -*- coding: utf-8 -*-
r"""
自动数据采集器 —— 每 N 秒存一帧图像 + 一段 CSI，供 AI 自己看图标注

输出：
    raw/auto/<idx>_<ts>.jpg   摄像头画面
    raw/auto/<idx>_<ts>.npz   CSI 窗口 + 物理指标
    raw/auto/index.json       索引（含时间、物理指标）

用法：
    python auto_record.py --seconds 120 --fps 1
"""
import sys
import os
import time
import json
import argparse

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import serial
import cv2

from csi_io import parse_csi_line
from unified_dataset import csibench_norm, N_SUB, WIN

OUT = r"F:\newwork\csi_firmware\tools\raw\auto"
BASELINE_PATH = r"F:\newwork\csi_firmware\tools\raw\amp_baseline.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM12")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--seconds", type=float, default=120)
    ap.add_argument("--fps", type=float, default=1.0,
                    help="每秒存几组")
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    for f in os.listdir(OUT):
        try:
            os.remove(os.path.join(OUT, f))
        except Exception:
            pass

    base = 7.627
    try:
        with open(BASELINE_PATH, encoding="utf-8") as f:
            base = float(json.load(f)["amp_mean"])
    except Exception:
        pass

    cap = cv2.VideoCapture(args.cam, cv2.CAP_DSHOW)
    time.sleep(1.0)
    frame = None
    for _ in range(12):
        ok, f = cap.read()
        if ok and f is not None:
            frame = f
            break
        time.sleep(0.2)
    if frame is None:
        print("摄像头无画面")
        return

    ser = serial.Serial(args.port, args.baud, timeout=0.2)
    ser.setRTS(False)
    ser.setDTR(False)

    print(f"采集 {args.seconds} 秒，{args.fps} fps")
    print(f"基线 {base:.3f}   输出 {OUT}")
    print()

    t0 = time.time()
    next_t = 0.0
    idx = 0
    buf = []
    index = []

    while time.time() - t0 < args.seconds:
        line = ser.readline().decode("utf-8", errors="ignore").strip()
        if line:
            p = parse_csi_line(line)
            if p is not None:
                r, iq = p
                if iq.size >= N_SUB * 2:
                    a = iq.astype(np.float32).reshape(-1, 2)
                    buf.append(np.sqrt(a[:, 0] ** 2 + a[:, 1] ** 2)
                               [:N_SUB])
                    if len(buf) > 1200:
                        buf = buf[-1200:]

        el = time.time() - t0
        if el >= next_t and len(buf) >= WIN:
            seg = np.stack(buf[-WIN:])
            if seg.shape[0] == WIN:
                x = csibench_norm(seg.astype(np.float32))
                mad = float(np.abs(np.diff(x, axis=0)).mean())
                amp = float(seg.mean())
                ratio = amp / max(base, 1e-6)

                for _ in range(5):
                    ok, f2 = cap.read()
                    if ok and f2 is not None:
                        frame = f2
                        break

                idx += 1
                stem = f"{idx:04d}"
                cv2.imwrite(os.path.join(OUT, stem + ".jpg"), frame,
                            [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                np.savez_compressed(os.path.join(OUT, stem + ".npz"),
                                    csi=seg, amp=amp, mad=mad, ratio=ratio)
                index.append({"idx": idx, "t": round(el, 2),
                              "amp": round(amp, 4),
                              "mad": round(mad, 6),
                              "ratio": round(ratio, 4)})
                if idx % 10 == 0:
                    print(f"  #{idx:03d} t={el:5.1f}s "
                          f"幅度={amp:5.2f} 比值={ratio:.3f} "
                          f"MAD={mad:.5f}")
                next_t = el + 1.0 / max(args.fps, 0.1)

    ser.close()
    cap.release()

    with open(os.path.join(OUT, "index.json"), "w",
              encoding="utf-8") as f:
        json.dump({"baseline": base, "n": idx, "items": index},
                  f, ensure_ascii=False, indent=1)

    print()
    print("=" * 60)
    print(f"完成：{idx} 组 → {OUT}")
    if index:
        amps = np.array([i["amp"] for i in index])
        mads = np.array([i["mad"] for i in index])
        rats = np.array([i["ratio"] for i in index])
        print(f"  幅度 {amps.min():.2f}~{amps.max():.2f} "
              f"均值 {amps.mean():.2f}")
        print(f"  比值 {rats.min():.3f}~{rats.max():.3f}")
        print(f"  MAD  {mads.min():.5f}~{mads.max():.5f}")
        n_occ = int((rats < 0.88).sum())
        print(f"  判有人 {n_occ}/{idx} = {n_occ/idx*100:.0f}%")
    print("=" * 60)


if __name__ == "__main__":
    main()
