# -*- coding: utf-8 -*-
r"""
核心实验：采样率对动作识别的影响
在 ESP-Fi HAR 公开数据集上做 —— 用别人的、可复现的数据验证我们的核心论点

实验设计：
    原始数据 100 Hz（实测 98.5 Hz，每段 10 秒）
    ├─ 条件 A：100 Hz（原样）
    ├─ 条件 B：50 Hz（2 倍降采样）
    ├─ 条件 C：20 Hz（5 倍降采样，模拟 RuView 的采样率）
    └─ 条件 D：10 Hz（10 倍降采样）
    同样的特征 + 同样的模型 + 同样的划分（跨受试者）

关注指标：
    总体准确率 / macro-F1
    以及最重要的 —— 跌倒(fall)的精确率、召回率、F1

用法:
    python exp_sampling_rate.py
"""
import glob
import os
import sys
import warnings

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
warnings.filterwarnings("ignore")

import numpy as np
from scipy.io import loadmat

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
rcParams["axes.unicode_minus"] = False

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

DATA = r"F:\newwork\refs\ESP-Fi-HAR-src\ESP-Fi-HAR-main\Model Code\Data"
ACT = ["arm_wave", "fall", "jump", "run", "squat", "turn", "walk"]
CN = {"arm_wave": "挥手", "fall": "跌倒", "jump": "跳跃", "run": "跑步",
      "squat": "蹲下", "turn": "转身", "walk": "行走"}
FS0 = 100.0          # 原始采样率（实测 98.5，取整 100）


def load_split(split):
    X, y = [], []
    for lab, a in enumerate(ACT):
        files = sorted(glob.glob(os.path.join(DATA, split, a, "*.mat")))
        for fp in files:
            try:
                m = loadmat(fp)["CSIamp"]
                if m.shape == (52, 950):
                    m = m.T
                if m.shape != (950, 52):
                    continue
                X.append(m.astype(np.float32))
                y.append(lab)
            except Exception:
                pass
    return X, np.array(y)


def decimate(x, factor):
    """简单降采样：每隔 factor 取一个（已做简单抗混叠用均值）"""
    if factor <= 1:
        return x
    T = x.shape[0]
    n = T // factor
    # 块平均作为抗混叠
    return x[:n * factor].reshape(n, factor, -1).mean(axis=1)


def feats(x, fs):
    """x: (T,52), fs: 该条件的采样率"""
    T, K = x.shape
    f = []
    f.append(float(x.mean()))
    f.append(float(x.std()))
    f.append(float(x.max() - x.min()))

    sub = x.std(axis=0)
    f.append(float(sub.mean()))
    f.append(float(sub.max()))
    f.append(float(sub.std()))

    d = np.diff(x, axis=0)
    de = np.sqrt(np.mean(d ** 2, axis=1))
    f.append(float(de.mean()))
    f.append(float(de.std()))
    f.append(float(de.max()))
    f.append(float(np.percentile(de, 95)))

    # 物理频段能量占比（0.1~1 / 1~2 / 2~5 / 5~10 Hz）
    sig = x.mean(axis=1)
    sig = sig - sig.mean()
    n = len(sig)
    power = np.abs(np.fft.rfft(sig)) ** 2
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    total = power[1:].sum() + 1e-12
    for lo, hi in [(0.1, 1), (1, 2), (2, 5), (5, 10)]:
        m = (freqs >= lo) & (freqs < hi)
        f.append(float(power[m].sum() / total))

    # 前后半段对比（跌倒的冲击特征）
    h = T // 2
    e1 = float(np.sqrt(np.mean(np.diff(x[:h], axis=0) ** 2)))
    e2 = float(np.sqrt(np.mean(np.diff(x[h:], axis=0) ** 2)))
    f.append(e1)
    f.append(e2)
    f.append(e2 / (e1 + 1e-6))

    f.append(float(np.sum(np.abs(np.diff(np.sign(sig))) > 0) / n))
    return f


def run_condition(Xtr, ytr, Xte, yte, factor, fs_label):
    Xtr_f = np.array([feats(decimate(x, factor), fs_label) for x in Xtr])
    Xte_f = np.array([feats(decimate(x, factor), fs_label) for x in Xte])

    clf = RandomForestClassifier(n_estimators=400, class_weight="balanced",
                                 random_state=42, n_jobs=-1)
    clf.fit(Xtr_f, ytr)
    yp = clf.predict(Xte_f)

    acc = accuracy_score(yte, yp)
    f1m = f1_score(yte, yp, average="macro")
    i_fall = ACT.index("fall")
    cm = confusion_matrix(yte, yp, labels=range(len(ACT)))

    # 跌倒指标
    tp = cm[i_fall, i_fall]
    fn = cm[i_fall, :].sum() - tp
    fp = cm[:, i_fall].sum() - tp
    tn = cm.sum() - tp - fn - fp
    rec = tp / (tp + fn) if (tp + fn) else 0
    prec = tp / (tp + fp) if (tp + fp) else 0
    f1f = 2 * prec * rec / (prec + rec) if (prec + rec) else 0
    fpr = fp / (fp + tn) if (fp + tn) else 0

    return dict(fs=fs_label, factor=factor, n_frame=Xtr[0].shape[0] // factor,
                acc=acc, f1=f1m, fall_prec=prec, fall_rec=rec,
                fall_f1=f1f, fall_fpr=fpr, cm=cm, yp=yp)


def main():
    print("=" * 74)
    print("核心实验：采样率对 WiFi CSI 动作识别的影响")
    print("数据集：ESP-Fi HAR（公开，CC BY 4.0）")
    print("划分：跨受试者（7 人训练 / 1 人测试）")
    print("=" * 74)

    print("\n[1] 加载数据 ...")
    Xtr, ytr = load_split("train_amp")
    Xte, yte = load_split("test_amp")
    print(f"  训练 {len(ytr)} 个，测试 {len(yte)} 个")
    print(f"  每段 {Xtr[0].shape[0]} 帧 × {Xtr[0].shape[1]} 子载波")
    print(f"  原始采样率 {FS0:.0f} Hz → 每段 {Xtr[0].shape[0]/FS0:.2f} 秒")

    conditions = [
        (1, 100.0, "100 Hz（原始）"),
        (2, 50.0, "50 Hz"),
        (5, 20.0, "20 Hz（模拟 RuView）"),
        (10, 10.0, "10 Hz"),
    ]

    results = []
    for factor, fs, label in conditions:
        print(f"\n[2] 条件 {label} —— 每段 {Xtr[0].shape[0]//factor} 帧")
        r = run_condition(Xtr, ytr, Xte, yte, factor, fs)
        results.append(r)
        print(f"  总体准确率   : {r['acc']*100:.2f}%")
        print(f"  macro-F1     : {r['f1']:.4f}")
        print(f"  跌倒 精确率  : {r['fall_prec']:.3f}")
        print(f"  跌倒 召回率  : {r['fall_rec']:.3f}")
        print(f"  跌倒 F1      : {r['fall_f1']:.3f}")
        print(f"  跌倒 误报率  : {r['fall_fpr']:.3f}")

    # ---------- 汇总表 ----------
    print("\n" + "=" * 74)
    print("汇总对比")
    print("=" * 74)
    print(f"{'条件':<22}{'帧数':>7}{'准确率':>10}{'macroF1':>10}"
          f"{'跌倒F1':>9}{'跌倒召回':>10}{'跌倒误报':>10}")
    print("-" * 74)
    for r in results:
        lbl = f"{r['fs']:.0f} Hz"
        print(f"{lbl:<22}{r['n_frame']:>7}{r['acc']*100:>9.2f}%"
              f"{r['f1']:>10.4f}{r['fall_f1']:>9.3f}"
              f"{r['fall_rec']:>10.3f}{r['fall_fpr']:>10.3f}")

    # ---------- 画图 ----------
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    labels = [f"{r['fs']:.0f} Hz" for r in results]
    x = np.arange(len(labels))

    ax = axes[0]
    ax.bar(x, [r["acc"] * 100 for r in results], color="#2E5C8A", alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("准确率 (%)"); ax.set_ylim(0, 100)
    ax.set_title("总体准确率", fontweight="bold")
    for i, r in enumerate(results):
        ax.text(i, r["acc"] * 100 + 1.5, f"{r['acc']*100:.1f}",
                ha="center", fontsize=10)
    ax.grid(alpha=0.25, axis="y")

    ax = axes[1]
    w = 0.35
    ax.bar(x - w/2, [r["f1"] for r in results], w, label="macro-F1", color="#2E8B57")
    ax.bar(x + w/2, [r["fall_f1"] for r in results], w, label="跌倒 F1", color="#B03A2E")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("F1"); ax.set_ylim(0, 1)
    ax.set_title("macro-F1 与跌倒 F1", fontweight="bold")
    ax.legend(); ax.grid(alpha=0.25, axis="y")

    ax = axes[2]
    ax.bar(x, [r["fall_fpr"] for r in results], color="#D2691E", alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("跌倒误报率"); ax.set_title("跌倒误报率（越低越好）", fontweight="bold")
    for i, r in enumerate(results):
        ax.text(i, r["fall_fpr"] + 0.01, f"{r['fall_fpr']:.2f}",
                ha="center", fontsize=10)
    ax.grid(alpha=0.25, axis="y")

    plt.suptitle("采样率对 CSI 动作识别的影响（ESP-Fi HAR 公开数据，跨受试者）",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    out = r"F:\newwork\csi_firmware\tools\raw\exp_sampling_rate.png"
    plt.savefig(out, dpi=140, bbox_inches="tight")
    print(f"\n[3] 对比图: {out}")

    # ---------- 结论 ----------
    base = results[0]
    print("\n" + "=" * 74)
    print("结论（相对 100 Hz 原始数据）")
    print("=" * 74)
    for r in results[1:]:
        d_acc = (r["acc"] - base["acc"]) * 100
        d_f1 = r["f1"] - base["f1"]
        d_ff = r["fall_f1"] - base["fall_f1"]
        print(f"  {r['fs']:.0f} Hz: 准确率 {d_acc:+.1f} 点, "
              f"macro-F1 {d_f1:+.4f}, 跌倒F1 {d_ff:+.3f}")


if __name__ == "__main__":
    main()
