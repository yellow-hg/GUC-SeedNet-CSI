# -*- coding: utf-8 -*-
r"""
空房间校准 —— 建立一个"无人"基准，让判据不再靠拍脑袋

用法:
    python calibrate.py --port COM12 --seconds 25

要求:
    · 房间里必须真的没有人（包括不要有人在门口）
    · 期间不要碰板子、不要敲键盘

输出:
    raw/baseline_empty.json   —— 保存基准，看板会自动读取
"""
import argparse
import json
import os
import sys
import time
from collections import deque

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import serial
from csi_io import parse_csi_line

OUT = r"raw/baseline_empty.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM12")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--seconds", type=float, default=25)
    ap.add_argument("--fs", type=float, default=200)
    ap.add_argument("--win", type=float, default=0.6)
    args = ap.parse_args()

    try:
        ser = serial.Serial(args.port, args.baud, timeout=0.2)
        ser.setRTS(False)
        ser.setDTR(False)
    except Exception as e:
        print(f"打不开串口 {args.port}: {e}")
        return

    need = int(args.fs * args.win)
    buf = deque(maxlen=need * 4)

    print("=" * 70)
    print("空房间校准")
    print("=" * 70)
    print("⚠️  请确认：房间里真的没有人，且不要碰板子/键盘")
    print(f"    采集 {args.seconds:.0f} 秒……\n")

    stds, difs, amps, rssis = [], [], [], []
    t0 = time.time()
    nxt = 0.0
    n_frames = 0

    try:
        while True:
            line = ser.readline().decode("utf-8", errors="ignore").strip()
            if not line:
                continue
            p = parse_csi_line(line)
            if p is None:
                continue
            rssi, iq = p
            if iq.size < 4:
                continue
            a = iq.astype(np.float32).reshape(-1, 2)
            amp = np.sqrt(a[:, 0] ** 2 + a[:, 1] ** 2)
            buf.append(amp)
            n_frames += 1

            el = time.time() - t0
            if el >= args.seconds:
                break
            if el < nxt:
                continue
            nxt = el + 0.2

            if len(buf) < need:
                continue
            A = np.array(list(buf)[-need:])
            std = float(A.std(axis=0).mean())
            dif = float(np.sqrt(np.mean(np.diff(A, axis=0) ** 2)))
            ma = float(A.mean())
            stds.append(std); difs.append(dif); amps.append(ma)
            rssis.append(rssi)

            sys.stdout.write(
                f"\r  采样中 {el:5.1f}s  std={std:.3f}  dif={dif:.3f}  "
                f"amp={ma:.2f}  rssi={rssi}")
            sys.stdout.flush()

    except KeyboardInterrupt:
        pass
    finally:
        try:
            ser.close()
        except Exception:
            pass

    if len(stds) < 8:
        print("\n\n样本太少，校准失败。检查串口和 TX 板。")
        return

    s = np.array(stds); d = np.array(difs)
    am = np.array(amps); rs = np.array(rssis)

    print("\n\n" + "=" * 70)
    print("空房间基准（无人）")
    print("=" * 70)
    print(f"  采样时长     : {args.seconds:.0f} 秒（{len(s)} 个窗口，{n_frames} 帧）")
    print(f"  采样率       : {n_frames/args.seconds:.1f} Hz")
    print()
    print(f"{'指标':<14}{'均值':>10}{'最低':>10}{'最高':>10}{'P95':>10}{'P99':>10}")
    print("-" * 70)
    for name, v in [("std（时间域）", s), ("dif（帧间）", d),
                    ("幅度均值", am), ("RSSI", rs)]:
        print(f"{name:<14}{v.mean():>10.3f}{v.min():>10.3f}"
              f"{v.max():>10.3f}{np.percentile(v,95):>10.3f}"
              f"{np.percentile(v,99):>10.3f}")

    # 阈值 = 空房间最高值 × 安全系数
    k = 1.8
    thr_std = float(np.percentile(s, 99) * k)
    thr_dif = float(np.percentile(d, 99) * k)
    thr_shift = float(max(0.06, am.std() / max(am.mean(), 1e-6) * 4))

    print()
    print("=" * 70)
    print(f"推荐阈值（空房间 P99 × {k}）")
    print("=" * 70)
    print(f"  std 阈值      : {thr_std:.4f}   ← 空房间最高 {np.percentile(s,99):.4f}")
    print(f"  dif 阈值      : {thr_dif:.4f}   ← 空房间最高 {np.percentile(d,99):.4f}")
    print(f"  电平偏移阈值  : {thr_shift*100:.1f}%   ← 空房间幅度波动 "
          f"{am.std()/am.mean()*100:.1f}%")
    print()
    print("  判读：")
    print(f"    当前 std {s.mean():.3f} < 阈值 {thr_std:.3f} → 应判「无人」")
    if s.max() >= thr_std:
        print(f"    ⚠️ 但空房间里出现了 {s.max():.3f} 的峰值，仍可能误报")
        print(f"       → 建议把系数从 {k} 调到 {2.5}")
    else:
        print(f"    ✅ 空房间全程低于阈值，不会误报")

    base = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "duration_sec": args.seconds,
        "n_windows": len(s),
        "fs_hz": round(n_frames / args.seconds, 2),
        "std": {"mean": float(s.mean()), "p95": float(np.percentile(s, 95)),
                "p99": float(np.percentile(s, 99)), "max": float(s.max())},
        "dif": {"mean": float(d.mean()), "p95": float(np.percentile(d, 95)),
                "p99": float(np.percentile(d, 99)), "max": float(d.max())},
        "amp": {"mean": float(am.mean()), "std": float(am.std()),
                "min": float(am.min()), "max": float(am.max())},
        "rssi": {"mean": float(rs.mean()), "min": int(rs.min()),
                 "max": int(rs.max())},
        "thresholds": {"std": thr_std, "dif": thr_dif,
                       "level_shift": thr_shift},
    }
    os.makedirs("raw", exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(base, f, ensure_ascii=False, indent=2)
    print(f"\n  基准已保存: {OUT}")
    print("  看板启动时会自动读取这个文件")
    print("=" * 70)


if __name__ == "__main__":
    main()
