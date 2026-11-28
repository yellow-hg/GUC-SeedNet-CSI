# -*- coding: utf-8 -*-
r"""
摄像头 + CSI 同步记录器 —— 建立带真值标签的数据

采集方式：
    每 3 秒保存一张照片 + 一段 2 秒 CSI 窗口
    输出到 raw/campairs/

用法：
    python cam_csi_pairs.py --seconds 60 --interval 3
"""
import sys
import os
import time
import argparse

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import serial
import cv2

from csi_io import parse_csi_line
from unified_dataset import csibench_norm, N_SUB, WIN

OUT = r"F:\newwork\csi_firmware\tools\raw\campairs"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM12")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--interval", type=float, default=3.0)
    ap.add_argument("--cam", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    for f in os.listdir(OUT):
        try:
            os.remove(os.path.join(OUT, f))
        except Exception:
            pass

    cap = cv2.VideoCapture(args.cam, cv2.CAP_DSHOW)
    time.sleep(1.0)
    for _ in range(10):
        ret, frame = cap.read()
        if ret and frame is not None:
            break
        time.sleep(0.2)
    if frame is None:
        print("摄像头无画面")
        return

    ser = serial.Serial(args.port, args.baud, timeout=0.2)
    ser.setRTS(False)
    ser.setDTR(False)

    print(f"开始记录 {args.seconds} 秒，每 {args.interval} 秒一组")
    print(f"输出目录 {OUT}")
    print()

    t0 = time.time()
    next_shot = 0.0
    idx = 0
    buf = []
    rows = []

    while time.time() - t0 < args.seconds:
        line = ser.readline().decode("utf-8", errors="ignore").strip()
        if line:
            p = parse_csi_line(line)
            if p is not None:
                r, iq = p
                if iq.size >= N_SUB * 2:
                    a = iq.astype(np.float32).reshape(-1, 2)
                    buf.append(np.sqrt(a[:, 0] ** 2 + a[:, 1] ** 2))
                    buf = buf[-1000:]

        elapsed = time.time() - t0
        if elapsed >= next_shot and len(buf) >= 100:
            # 取最近 2 秒
            n_win = 400
            seg = np.stack(buf[-min(len(buf), n_win):])
            if seg.shape[0] >= WIN:
                seg = seg[-WIN:, :N_SUB]
                x = csibench_norm(seg.astype(np.float32))
                mad = float(np.abs(np.diff(x, axis=0)).mean())
                amp = float(seg.mean())

                # 摄像头
                for _ in range(4):
                    ret, f2 = cap.read()
                    if ret and f2 is not None:
                        frame = f2
                        break

                idx += 1
                ipath = os.path.join(OUT, f"p{idx:03d}.jpg")
                npath = os.path.join(OUT, f"p{idx:03d}.npy")
                cv2.imwrite(ipath, frame,
                            [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                np.save(npath, seg)

                rows.append((idx, elapsed, amp, mad))
                print(f"  #{idx:02d}  t={elapsed:5.1f}s  "
                      f"幅度={amp:6.3f}  MAD={mad:.5f}")
            next_shot = elapsed + args.interval

    ser.close()
    cap.release()

    print()
    print("=" * 60)
    print(f"完成：{idx} 组 → {OUT}")
    if rows:
        amps = np.array([r[2] for r in rows])
        mads = np.array([r[3] for r in rows])
        print(f"  幅度: {amps.min():.2f} ~ {amps.max():.2f}  "
              f"均值 {amps.mean():.2f}  标准差 {amps.std():.3f}")
        print(f"  MAD : {mads.min():.5f} ~ {mads.max():.5f}  "
              f"均值 {mads.mean():.5f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
