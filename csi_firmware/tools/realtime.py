# -*- coding: utf-8 -*-
r"""
实时动作识别

用法:
    python realtime.py --model raw/demo_model.pkl
    python realtime.py --model raw/demo_model.pkl --port COM12

工作原理:
    串口读 CSI → 维护最近 2 秒的滑动缓冲 → 每 1 秒提特征预测一次
    → 对最近 3 次预测做多数投票（减少闪烁）→ 打印
"""
import argparse
import pickle
import sys
import threading
import time
from collections import Counter, deque

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import serial

from csi_io import parse_csi_line
from train_demo import feats


def reader_thread(ser, buf, stop_flag, stats):
    """持续读串口，把 (rssi, amp, phase) 放进环形缓冲"""
    while not stop_flag.is_set():
        try:
            line = ser.readline().decode("utf-8", errors="ignore").strip()
        except Exception:
            break
        if not line:
            continue
        stats["lines"] += 1
        parsed = parse_csi_line(line)
        if parsed is None:
            continue
        rssi, iq = parsed
        if iq.size < 4:
            continue
        a = iq.astype(np.float32).reshape(-1, 2)
        imag, real = a[:, 0], a[:, 1]
        amp = np.sqrt(real ** 2 + imag ** 2)
        ph = np.arctan2(imag, real)
        buf.append((time.time(), rssi, amp, ph))
        stats["frames"] += 1
        stats["rssi"] = rssi


def bar(p, width=10):
    n = int(round(p * width))
    return "█" * n + "░" * (width - n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="raw/demo_model.pkl")
    ap.add_argument("--port", default="COM12")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--window", type=float, default=2.0)
    ap.add_argument("--interval", type=float, default=1.0)
    ap.add_argument("--smooth", type=int, default=3)
    ap.add_argument("--duration", type=float, default=0,
                    help="运行几秒后自动停止，0=一直跑")
    args = ap.parse_args()

    with open(args.model, "rb") as fh:
        M = pickle.load(fh)
    clf = M["model"]
    labels = M["labels"]
    CN = M.get("cn", {})
    fs = M.get("fs", 200.0)

    need = int(args.window * fs)

    print("=" * 66)
    print("实时动作识别")
    print("=" * 66)
    print(f"  串口   : {args.port}")
    print(f"  模型   : {args.model}")
    print(f"  类别   : {', '.join(CN.get(l, l) for l in labels)}")
    print(f"  窗口   : {args.window} 秒（约 {need} 帧）")
    print("=" * 66)
    print("  按 Ctrl+C 停止\n")

    try:
        ser = serial.Serial(args.port, args.baud, timeout=0.2)
        ser.setRTS(False)
        ser.setDTR(False)
    except Exception as e:
        print(f"打不开串口 {args.port}: {e}")
        print("提示：先关掉 idf.py monitor（Ctrl+]）和其他采集脚本")
        return

    buf = deque(maxlen=need * 3)
    stop_flag = threading.Event()
    stats = {"lines": 0, "frames": 0, "rssi": 0}
    th = threading.Thread(target=reader_thread,
                          args=(ser, buf, stop_flag, stats), daemon=True)
    th.start()

    hist = deque(maxlen=max(1, args.smooth))
    t0 = time.time()
    last_pred = t0
    last_rx = 0

    try:
        while True:
            now = time.time()
            if args.duration and now - t0 > args.duration:
                break
            if now - last_pred < args.interval:
                time.sleep(0.05)
                continue
            last_pred = now

            # 采样率与丢包监控
            dt = now - t0
            fps = stats["frames"] / dt if dt > 0 else 0

            if len(buf) < need:
                sys.stdout.write(
                    f"\r  预热中 {len(buf)}/{need} 帧 "
                    f"（{fps:.0f} Hz  {stats['rssi']} dBm）        ")
                sys.stdout.flush()
                continue

            # 取最近 window 秒
            arr = list(buf)[-need:]
            amp = np.array([x[2] for x in arr])
            ph = np.array([x[3] for x in arr])
            rssi = np.array([x[1] for x in arr]).mean()

            x = np.array([feats(amp, ph)], dtype=np.float32)
            proba = clf.predict_proba(x)[0]
            k = int(np.argmax(proba))
            hist.append(labels[k])

            # 平滑：多数投票
            vote = Counter(hist).most_common(1)[0][0]
            vi = labels.index(vote)
            conf = proba[vi]

            # 组装显示
            top = np.argsort(proba)[::-1][:3]
            seg = "  ".join(
                f"{CN.get(labels[i], labels[i])} {proba[i]*100:>4.0f}%"
                for i in top)
            mark = "🔥" if vote != (labels[k]) else "  "
            sys.stdout.write(
                f"\r[{dt:5.1f}s] {CN.get(vote, vote):<6} {bar(conf)} "
                f"{conf*100:>4.0f}% {mark} | {seg} | "
                f"{len(amp)}帧 {fps:>3.0f}Hz {rssi:>4.0f}dBm   ")
            sys.stdout.flush()

            last_rx = stats["frames"]

    except KeyboardInterrupt:
        pass
    finally:
        stop_flag.set()
        time.sleep(0.1)
        try:
            ser.close()
        except Exception:
            pass
        print("\n\n" + "=" * 66)
        dur = time.time() - t0
        print(f"  运行 {dur:.0f} 秒，收到 {stats['frames']} 帧，"
              f"平均 {stats['frames']/max(dur,1):.0f} Hz")
        print("=" * 66)


if __name__ == "__main__":
    main()
