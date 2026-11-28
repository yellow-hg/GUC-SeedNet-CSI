# -*- coding: utf-8 -*-
r"""
在 ESP-Fi HAR 公开数据集上跑基线
数据: 950(时间) × 52(子载波) 的 CSI 幅度矩阵
划分: 官方划分 —— train_amp(受试者2-8) 训练, test_amp(受试者1) 测试 = 跨人验证

用法:
    python bench_espfi.py "F:\newwork\refs\ESP-Fi-HAR-src\ESP-Fi-HAR-main\Model Code\Data"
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
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             classification_report, f1_score)

ACTIVITIES = ["arm_wave", "fall", "jump", "run", "squat", "turn", "walk"]
CN = {"arm_wave": "挥手", "fall": "跌倒", "jump": "跳跃", "run": "跑步",
      "squat": "蹲下", "turn": "转身", "walk": "行走"}


def extract_features(x):
    """x: (950, 52) 幅度矩阵 -> 特征向量"""
    T, K = x.shape
    f = {}

    # 全局
    f["amp_mean"] = float(x.mean())
    f["amp_std"] = float(x.std())
    f["amp_range"] = float(x.max() - x.min())

    # 子载波维度
    sub_std = x.std(axis=0)
    f["sub_std_mean"] = float(sub_std.mean())
    f["sub_std_max"] = float(sub_std.max())
    f["sub_std_std"] = float(sub_std.std())

    # 时间维度
    d = np.diff(x, axis=0)
    de = np.sqrt(np.mean(d ** 2, axis=1))
    f["diff_mean"] = float(de.mean())
    f["diff_std"] = float(de.std())
    f["diff_max"] = float(de.max())
    f["diff_p95"] = float(np.percentile(de, 95))

    # 频域（归一化频率，不依赖 fs）
    sig = x.mean(axis=1)
    sig = sig - sig.mean()
    n = len(sig)
    power = np.abs(np.fft.rfft(sig)) ** 2
    freqs = np.fft.rfftfreq(n)
    total = power[1:].sum() + 1e-12
    bands = [(0.005, 0.02), (0.02, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 0.5)]
    for i, (lo, hi) in enumerate(bands):
        m = (freqs >= lo) & (freqs < hi)
        f[f"band{i}"] = float(power[m].sum() / total)
    f["spec_centroid"] = float((freqs[1:] * power[1:]).sum() / total)

    # 局部变化能量（前后半段对比，跌倒的特征）
    half = T // 2
    f["diff_first_half"] = float(np.sqrt(np.mean(np.diff(x[:half], axis=0) ** 2)))
    f["diff_second_half"] = float(np.sqrt(np.mean(np.diff(x[half:], axis=0) ** 2)))
    f["diff_ratio"] = f["diff_second_half"] / (f["diff_first_half"] + 1e-6)

    # 过零率
    zc = np.sum(np.abs(np.diff(np.sign(sig))) > 0)
    f["zcr"] = float(zc / n)

    return f


def load_split(root, split):
    X, y = [], []
    for label, act in enumerate(ACTIVITIES):
        files = sorted(glob.glob(os.path.join(root, split, act, "*.mat")))
        for fp in files:
            try:
                m = loadmat(fp)["CSIamp"]
                if m.shape == (52, 950):
                    m = m.T
                if m.shape != (950, 52):
                    continue
                X.append(list(extract_features(m).values()))
                y.append(label)
            except Exception as e:
                print(f"  跳过 {fp}: {e}")
        print(f"  {act:<10} {len(files):>3} 个")
    return np.array(X, dtype=np.float32), np.array(y)


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else \
        r"F:\newwork\refs\ESP-Fi-HAR-src\ESP-Fi-HAR-main\Model Code\Data"

    print("=" * 64)
    print("ESP-Fi HAR 公开数据集基线（官方 subject-disjoint train/test：受试者 2–8 训练 / 1 测试）")
    print("=" * 64)

    print("\n[1] 加载训练集（受试者 2-8）")
    Xtr, ytr = load_split(root, "train_amp")
    print(f"  合计 {len(ytr)} 个样本")

    print("\n[2] 加载测试集（受试者 1）")
    Xte, yte = load_split(root, "test_amp")
    print(f"  合计 {len(yte)} 个样本")

    print(f"\n[3] 特征维度: {Xtr.shape[1]}")

    print("\n[4] 训练随机森林 ...")
    clf = RandomForestClassifier(n_estimators=400, max_depth=None,
                                 class_weight="balanced",
                                 random_state=42, n_jobs=-1)
    clf.fit(Xtr, ytr)

    yp = clf.predict(Xte)
    acc = accuracy_score(yte, yp)
    f1m = f1_score(yte, yp, average="macro")

    print("\n[5] 跨受试者测试结果")
    print(f"  准确率    : {acc*100:.2f}%")
    print(f"  macro-F1  : {f1m:.4f}")
    print()
    print(classification_report(yte, yp,
                                target_names=[CN[a] for a in ACTIVITIES],
                                digits=3, zero_division=0))

    cm = confusion_matrix(yte, yp, labels=range(len(ACTIVITIES)))
    print("  混淆矩阵（行=真实，列=预测）:")
    hdr = "          " + "".join(f"{CN[a]:>6}" for a in ACTIVITIES)
    print(hdr)
    for i, a in enumerate(ACTIVITIES):
        row = f"  {CN[a]:<6}" + "".join(f"{cm[i, j]:>6}" for j in range(len(ACTIVITIES)))
        print(row)

    print("\n[6] 特征重要性 Top 8")
    names = list(extract_features(np.ones((950, 52))).keys())
    imp = clf.feature_importances_
    for i in np.argsort(imp)[::-1][:8]:
        print(f"  {names[i]:<22} {imp[i]:.4f}")

    # ---------- 画图 ----------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    ax = axes[0]
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(ACTIVITIES)))
    ax.set_yticks(range(len(ACTIVITIES)))
    ax.set_xticklabels([CN[a] for a in ACTIVITIES], rotation=45, ha="right")
    ax.set_yticklabels([CN[a] for a in ACTIVITIES])
    ax.set_xlabel("预测")
    ax.set_ylabel("真实")
    ax.set_title(f"ESP-Fi HAR 混淆矩阵（官方 split）\nAccuracy {acc*100:.1f}%  macro-F1 {f1m:.3f}",
                 fontsize=12, fontweight="bold")
    for i in range(len(ACTIVITIES)):
        for j in range(len(ACTIVITIES)):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=9,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax)

    ax = axes[1]
    order = np.argsort(imp)[::-1][:10][::-1]
    ax.barh([names[i] for i in order], imp[order], color="#2E8B57")
    ax.set_title("特征重要性 Top 10", fontsize=12, fontweight="bold")
    ax.set_xlabel("重要性")
    ax.grid(alpha=0.3, axis="x")

    plt.tight_layout()
    out = r"F:\newwork\csi_firmware\tools\raw\espfi_baseline.png"
    plt.savefig(out, dpi=140, bbox_inches="tight")
    print(f"\n[7] 结果图: {out}")

    print("\n" + "=" * 64)
    if acc >= 0.90:
        print(f"✅ 准确率 {acc*100:.1f}%，公开数据集上表现优秀")
    elif acc >= 0.80:
        print(f"✅ 准确率 {acc*100:.1f}%，表现良好")
    elif acc >= 0.65:
        print(f"⚠️  准确率 {acc*100:.1f}%，一般")
    else:
        print(f"❌ 准确率 {acc*100:.1f}%，偏低")
    print("=" * 64)


if __name__ == "__main__":
    main()
