# -*- coding: utf-8 -*-
"""
CSI 数据可视化：检查数据质量、观察人体运动是否引起可分辨的变化

用法：
    python plot_csi.py data.csv
    python plot_csi.py data.csv --save fig.png
    python plot_csi.py data.csv --frames 0 300     # 只看第 0-300 帧
"""
import argparse
import sys

import numpy as np
import pandas as pd


def load(path):
    df = pd.read_csv(path)
    frame_id = df.iloc[:, 0].values
    ts = df.iloc[:, 1].values
    rssi = df.iloc[:, 2].values
    n_sub = df.iloc[:, 3].values
    amp = df.iloc[:, 4:].values
    return frame_id, ts, rssi, n_sub, amp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", help="receive.py 输出的 CSV")
    ap.add_argument("--save", default=None, help="保存图片路径")
    ap.add_argument("--frames", nargs=2, type=int, default=None,
                    help="只显示帧范围，如 --frames 0 300")
    args = ap.parse_args()

    try:
        import matplotlib
        if args.save:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import rcParams
        rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
        rcParams["axes.unicode_minus"] = False
    except ImportError:
        print("缺少 matplotlib，请执行：pip install -r requirements.txt")
        sys.exit(1)

    frame_id, ts, rssi, n_sub, amp = load(args.csv)
    print(f"共 {len(frame_id)} 帧，每帧 {amp.shape[1]} 个子载波")
    print(f"RSSI 均值 {rssi.mean():.1f} dBm，范围 [{rssi.min()}, {rssi.max()}]")

    if args.frames:
        a, b = args.frames
        mask = (frame_id >= a) & (frame_id <= b)
        frame_id, ts, rssi, amp = frame_id[mask], ts[mask], rssi[mask], amp[mask]
        print(f"截取后 {len(frame_id)} 帧")

    if len(frame_id) == 0:
        print("没有数据可画")
        return

    # 时间轴相对化
    t = ts - ts[0]

    fig, axes = plt.subplots(3, 1, figsize=(14, 10))

    # ① 幅度热力图
    ax = axes[0]
    im = ax.imshow(amp.T, aspect="auto", origin="lower",
                   extent=[t[0], t[-1], 0, amp.shape[1]],
                   cmap="viridis")
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("子载波编号")
    ax.set_title("CSI 幅度热力图（子载波 × 时间）")
    fig.colorbar(im, ax=ax, label="幅度")

    # ② 几个子载波的时序
    ax = axes[1]
    picks = [0, amp.shape[1] // 4, amp.shape[1] // 2, 3 * amp.shape[1] // 4]
    for i in picks:
        ax.plot(t, amp[:, i], label=f"子载波 {i}", linewidth=1)
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("幅度")
    ax.set_title("典型子载波的幅度时序（人体运动时应出现波动）")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)

    # ③ RSSI 与帧间能量
    ax = axes[2]
    energy = np.sqrt(np.mean(np.diff(amp, axis=0) ** 2, axis=1)) if len(amp) > 1 else np.array([0])
    ax.plot(t, rssi, label="RSSI (dBm)", linewidth=1, color="tab:orange")
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("RSSI (dBm)")
    ax2 = ax.twinx()
    ax2.plot(t[1:], energy, label="帧间变化能量", linewidth=1, color="tab:red", alpha=0.7)
    ax2.set_ylabel("帧间变化能量")
    ax.set_title("RSSI 与帧间变化能量（有动作时后者会升高）")
    ax.grid(alpha=0.3)

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8)

    plt.tight_layout()

    if args.save:
        plt.savefig(args.save, dpi=150, bbox_inches="tight")
        print(f"图片已保存：{args.save}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
