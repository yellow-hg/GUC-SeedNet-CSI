# -*- coding: utf-8 -*-
r"""
对比「无人」与「有人走动」两组 CSI 数据
输出：定量指标 + 对比图
用法: python compare.py raw\A_empty.csv raw\B_walk.csv
"""
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
rcParams["axes.unicode_minus"] = False


def load(path):
    df = pd.read_csv(path)
    # 丢弃列数不完整的行（串口读取从数据流中间开始时会产生 1 行截断）
    df = df.dropna(axis=0, how="any").reset_index(drop=True)
    ts = df.iloc[:, 1].values.astype(float)
    rssi = df.iloc[:, 2].values.astype(float)
    amp = df.iloc[:, 4:].values.astype(np.float32)
    return ts, rssi, amp


def metrics(name, ts, rssi, amp):
    # 帧间变化能量（反映信道时间变化剧烈程度）
    d = np.diff(amp, axis=0)
    energy = np.sqrt(np.mean(d ** 2, axis=1))

    # 每个子载波的时序标准差，再取均值（反映幅度起伏）
    sub_std = amp.std(axis=0)
    mean_sub_std = float(np.mean(sub_std))

    # 运动频带能量占比（0.5—3 Hz，人体走动的主频段）
    fs = len(ts) / (ts[-1] - ts[0]) if ts[-1] > ts[0] else 1.0
    spec_motion = 0.0
    if fs > 5 and len(amp) > 64:
        # 取平均幅度做时间序列
        sig = amp.mean(axis=1)
        sig = sig - sig.mean()
        n = len(sig)
        freqs = np.fft.rfftfreq(n, d=1.0 / fs)
        power = np.abs(np.fft.rfft(sig)) ** 2
        band = (freqs >= 0.3) & (freqs <= 5.0)
        if power.sum() > 0:
            spec_motion = float(power[band].sum() / power[1:].sum())

    return {
        "name": name,
        "frames": len(amp),
        "fs": fs,
        "rssi_mean": float(rssi.mean()),
        "rssi_std": float(rssi.std()),
        "rssi_range": (float(rssi.min()), float(rssi.max())),
        "frame_diff_energy": float(energy.mean()),
        "sub_std": mean_sub_std,
        "motion_band_ratio": spec_motion,
        "energy": energy,
        "amp": amp,
        "ts": ts - ts[0],
        "rssi": rssi,
    }


def main():
    p_empty = sys.argv[1] if len(sys.argv) > 1 else r"raw\A_empty.csv"
    p_walk = sys.argv[2] if len(sys.argv) > 2 else r"raw\B_walk.csv"

    te, re_, ae = load(p_empty)
    tw, rw, aw = load(p_walk)

    me = metrics("无人", te, re_, ae)
    mw = metrics("有人走动", tw, rw, aw)

    print("=" * 62)
    print("CSI 数据对比：无人 vs 有人走动")
    print("=" * 62)
    print(f"{'指标':<22}{'无人':>14}{'走动':>14}{'倍数':>10}")
    print("-" * 62)

    rows = [
        ("帧数", "frames", False),
        ("采样率 (Hz)", "fs", False),
        ("RSSI 均值 (dBm)", "rssi_mean", False),
        ("RSSI 标准差", "rssi_std", True),
        ("帧间变化能量", "frame_diff_energy", True),
        ("子载波幅度标准差", "sub_std", True),
        ("运动频带能量占比", "motion_band_ratio", True),
    ]
    for label, key, ratio in rows:
        ve, vw = me[key], mw[key]
        if ratio and ve not in (0, None):
            r = f"{vw / ve:.2f}x"
        else:
            r = "-"
        if isinstance(ve, float):
            print(f"{label:<22}{ve:>14.3f}{vw:>14.3f}{r:>10}")
        else:
            print(f"{label:<22}{ve:>14}{vw:>14}{r:>10}")

    print("-" * 62)

    # 判定
    ratio_energy = mw["frame_diff_energy"] / me["frame_diff_energy"] if me["frame_diff_energy"] else 0
    ratio_std = mw["sub_std"] / me["sub_std"] if me["sub_std"] else 0

    print()
    if ratio_energy > 2.0 or ratio_std > 1.8:
        print(f"✅ 差异显著：帧间变化能量 {ratio_energy:.2f}x，幅度标准差 {ratio_std:.2f}x")
        print("   → 人体动作在 CSI 中清晰可见，数据可用于后续分类建模")
    elif ratio_energy > 1.3 or ratio_std > 1.2:
        print(f"⚠️  有一定差异：帧间变化能量 {ratio_energy:.2f}x，幅度标准差 {ratio_std:.2f}x")
        print("   → 信号里有人体信息，但对比不够强，建议拉开距离或调整站位")
    else:
        print(f"❌ 差异不明显：帧间变化能量 {ratio_energy:.2f}x，幅度标准差 {ratio_std:.2f}x")
        print("   → 走动时信号几乎没有变化，需要检查站位/朝向")

    # ---------- 画图 ----------
    fig, axes = plt.subplots(2, 2, figsize=(15, 9))

    for ax, m in zip(axes[:, 0], [me, mw]):
        im = ax.imshow(m["amp"].T, aspect="auto", origin="lower",
                       extent=[0, m["ts"][-1], 0, m["amp"].shape[1]],
                       cmap="viridis")
        ax.set_title(f"{m['name']} —— 幅度热力图（{m['fs']:.0f} Hz）")
        ax.set_xlabel("时间 (s)")
        ax.set_ylabel("子载波编号")
        fig.colorbar(im, ax=ax, label="幅度")

    for ax, m, color in zip(axes[:, 1], [me, mw], ["tab:blue", "tab:red"]):
        ax.plot(m["ts"][1:], m["energy"], color=color, linewidth=1)
        ax.set_title(f"{m['name']} —— 帧间变化能量")
        ax.set_xlabel("时间 (s)")
        ax.set_ylabel("帧间变化能量")
        ax.grid(alpha=0.3)
        ax.axhline(m["frame_diff_energy"], color="k", linestyle="--",
                   linewidth=1, label=f"均值 {m['frame_diff_energy']:.2f}")
        ax.legend()

    plt.suptitle(f"CSI 对比：无人（帧间能量 {me['frame_diff_energy']:.2f}）"
                 f" vs 走动（{mw['frame_diff_energy']:.2f}）", fontsize=13)
    plt.tight_layout()
    out = "raw/compare.png"
    plt.savefig(out, dpi=140, bbox_inches="tight")
    print(f"\n对比图已保存：{out}")


if __name__ == "__main__":
    main()
