# -*- coding: utf-8 -*-
r"""
幅度闸门 —— 用物理量判定有人/无人（比神经网络可靠）

核心发现（2026-11-12 实测）：
    同一位置，幅度均值：
        空房间      9.15 ~ 9.25
        有人静止    6.11     （比值 0.66）
        有人走动    3.43     （比值 0.37）

    人越多、越靠近 TX-RX 连线，幅度下降越多。

用法：
    # 1. 采集空房间基线（必须确认房间真空！）
    python amplitude_gate.py --calibrate --seconds 60

    # 2. 实时判断
    python amplitude_gate.py --test --seconds 20

    # 3. 在 P1 数据上验证准确率
    python amplitude_gate.py --validate
"""
import sys
import os
import json
import time
import glob
import argparse

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import serial

from csi_io import parse_csi_line, load_csi_csv
from unified_dataset import N_SUB, WIN

BASELINE_PATH = r"F:\newwork\csi_firmware\tools\raw\amp_baseline.json"
WIN_SEC = 2.0           # 判定窗口（秒）
RATIO_EMPTY = 0.88      # 幅度比值 > 0.88 → 无人
RATIO_OCC = 0.88        # 幅度比值 < 0.88 → 有人


def capture_amp(port, baud, seconds, warm=0.8):
    ser = serial.Serial(port, baud, timeout=0.2)
    ser.setRTS(False)
    ser.setDTR(False)
    buf, rssi = [], []
    t0 = time.time()
    while time.time() - t0 < seconds:
        line = ser.readline().decode("utf-8", errors="ignore").strip()
        if not line:
            continue
        p = parse_csi_line(line)
        if p is None:
            continue
        r, iq = p
        if iq.size < N_SUB * 2:
            continue
        a = iq.astype(np.float32).reshape(-1, 2)
        buf.append(np.sqrt(a[:, 0] ** 2 + a[:, 1] ** 2)[:N_SUB])
        rssi.append(r)
    ser.close()
    if not buf:
        return None, 0
    return np.stack(buf), len(buf) / seconds


def window_amp_means(amp, fps, win_sec=WIN_SEC):
    """按时间切窗，返回每个窗口的幅度均值"""
    n_per = max(1, int(fps * win_sec))
    out = []
    for i in range(0, len(amp) - n_per + 1, n_per):
        out.append(float(amp[i:i + n_per].mean()))
    return np.array(out)


# ============================================================
# 1. 校准：采集空房间基线
# ============================================================
def do_calibrate(args):
    print("=" * 72)
    print("幅度闸门校准 —— 采集空房间基线")
    print("=" * 72)
    print()
    print("  ⚠️  重要：必须确认房间里没有人！")
    print("     包括坐着不动的人。关门、关窗、不要碰板子。")
    print()
    for i in range(5, 0, -1):
        sys.stdout.write(f"\r  {i} 秒后开始采集…")
        sys.stdout.flush()
        time.sleep(1)
    print("\r  开始采集                        ")

    amp, fps = capture_amp(args.port, args.baud, args.seconds)
    if amp is None:
        print("  ❌ 没采到数据")
        return
    print(f"  收到 {len(amp)} 帧 = {fps:.0f} Hz")

    m = float(amp.mean())
    s = float(amp.std())
    per_win = window_amp_means(amp, fps)
    print(f"  整段幅度均值 = {m:.3f}   标准差 = {s:.3f}")
    print(f"  分窗均值: min={per_win.min():.2f} max={per_win.max():.2f} "
          f"std={per_win.std():.3f}")

    # 帧间波动：帮助判断是否真无人
    x = amp[:min(len(amp), 200)]
    xn = x / (x.sum(axis=1, keepdims=True) + 1e-9)
    mad = float(np.abs(np.diff(xn, axis=0)).mean())
    print(f"  帧间 MAD = {mad:.5f}  "
          f"（空房间典型 0.0011，有人静止 0.0015+）")

    if mad > 0.00130:
        print()
        print("  ⚠️⚠️  警告：帧间波动偏高，房间里可能有静止的人！")
        print("        继续下去会导致「有人被判成无人」。")
        print("        建议确认房间真的空了之后重新校准。")
        print()
        if not args.force:
            print("  已中止。如确认房间确实是空的，加 --force 强制校准。")
            return

    bl = {"amp_mean": m, "amp_std": s,
          "fps": fps, "n_frames": int(len(amp)),
          "mad": mad,
          "ts": time.strftime("%Y-%m-%d %H:%M:%S")}
    os.makedirs(os.path.dirname(BASELINE_PATH), exist_ok=True)
    with open(BASELINE_PATH, "w", encoding="utf-8") as f:
        json.dump(bl, f, ensure_ascii=False, indent=2)
    print()
    print(f"  ✅ 基线已保存 → {BASELINE_PATH}")
    print(f"     空房间幅度均值 = {m:.3f}")
    print(f"     判定阈值：幅度比值 < {RATIO_OCC:.2f} → 有人")


# ============================================================
# 2. 实时判断
# ============================================================
def do_test(args):
    if not os.path.exists(BASELINE_PATH):
        print("❌ 还没有基线，先运行 --calibrate")
        return
    with open(BASELINE_PATH, encoding="utf-8") as f:
        bl = json.load(f)
    base = bl["amp_mean"]
    print("=" * 72)
    print(f"幅度闸门实时判断   基线 {base:.3f}（{bl['ts']}）")
    print("=" * 72)

    amp, fps = capture_amp(args.port, args.baud, args.seconds)
    if amp is None:
        print("没采到数据")
        return
    print(f"  收到 {len(amp)} 帧 = {fps:.0f} Hz\n")

    wins = window_amp_means(amp, fps)
    print("  {:^6}{:^12}{:^10}{:^12}".format(
        "窗口", "幅度均值", "比值", "判定"))
    print("  " + "-" * 42)
    occ = 0
    for i, v in enumerate(wins, 1):
        r = v / base
        verdict = "有人" if r < RATIO_OCC else "无人"
        if verdict == "有人":
            occ += 1
        print("  {:<6}{:<12.3f}{:<10.3f}{:^12}".format(i, v, r, verdict))
    print()
    print(f"  判为「有人」: {occ}/{len(wins)} = {occ/len(wins)*100:.0f}%")
    print(f"  整段幅度均值 {amp.mean():.3f}  比值 {amp.mean()/base:.3f}")


# ============================================================
# 3. 在 P1 数据上验证
# ============================================================
def do_validate(args):
    print("=" * 72)
    print("幅度闸门验证 —— 用 P1 标注数据")
    print("=" * 72)

    # 用 P1 空房间的幅度均值作为基线
    empty_means = []
    for f in sorted(glob.glob("raw/p1_empty_*.csv")):
        _, _, amp, _ = load_csi_csv(f)
        if len(amp) > 100:
            empty_means.append(float(amp.mean()))
    if not empty_means:
        print("缺 P1 empty 数据")
        return
    base = float(np.mean(empty_means))
    print(f"\n  P1 空房间幅度基线 = {base:.3f}")
    print(f"  （{len(empty_means)} 段，范围 "
          f"{min(empty_means):.2f}~{max(empty_means):.2f}）\n")

    classes = ["empty", "sit", "walk", "run", "turn", "jump",
               "wave", "squat", "fall"]
    cn = ["无人", "坐着", "行走", "跑步", "转身", "跳跃",
          "挥手", "蹲下", "跌倒"]

    print("  {:^8}{:^8}{:^14}{:^12}{:^10}".format(
        "类别", "段数", "幅度均值", "平均比值", "判为有人%"))
    print("  " + "-" * 56)

    total_ok = total = 0
    ratios = {}
    for tag, name in zip(classes, cn):
        fs = sorted(glob.glob(f"raw/p1_{tag}_*.csv"))
        vals, hits = [], 0
        for f in fs:
            _, _, amp, _ = load_csi_csv(f)
            if len(amp) < 200:
                continue
            wins = window_amp_means(amp[::2], 100.0)
            if len(wins) == 0:
                continue
            r = float(wins.mean()) / base
            vals.append(r)
            # empty 应判无人（比值>=阈值），其他应判有人（比值<阈值）
            if tag == "empty":
                ok = r >= RATIO_OCC
            else:
                ok = r < RATIO_OCC
            if ok:
                hits += 1
        if not vals:
            continue
        ratios[tag] = float(np.mean(vals))
        print("  {:^8}{:^8}{:^14.3f}{:^12.3f}{:^10.0f}".format(
            name, len(vals), np.mean([1.0 * v * base for v in vals]),
            np.mean(vals), hits / len(vals) * 100))
        total_ok += hits
        total += len(vals)

    print()
    print(f"  【幅度闸门总准确率】 {total_ok}/{total} = "
          f"{total_ok/total*100:.1f}%")
    print()
    print("  各类幅度比值（越小表示人影响越大）：")
    for tag, name in zip(classes, cn):
        if tag in ratios:
            r = ratios[tag]
            bar = "█" * int(r * 40)
            print(f"    {name:<4} {r:.3f}  {bar}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM12")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.calibrate:
        do_calibrate(args)
    elif args.test:
        do_test(args)
    elif args.validate:
        do_validate(args)
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
