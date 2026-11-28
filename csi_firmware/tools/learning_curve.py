# -*- coding: utf-8 -*-
r"""
学习曲线实验：每个类别采多少条才够？

思路:
    ESP-Fi HAR 每人每类有 10 次试次。
    我们模拟「只采 k 次」（k=1,2,3,5,7,10），
    其余条件不变（LOSO 8 折、同样的特征、同样的模型），
    看准确率怎么变。

    测试集始终固定为"留出的那个人的全部 10 次"，
    只变动训练集的大小 —— 这样才能公平反映"采得少"的影响。

用法: python learning_curve.py
"""
import sys
import warnings

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
warnings.filterwarnings("ignore")

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
rcParams["axes.unicode_minus"] = False

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

CACHE = r"F:\newwork\refs\espfi_cache.npz"
ACT_ID = [1, 2, 3, 4, 5, 6, 7]
CN = ["跑步", "行走", "跳跃", "蹲下", "挥手", "转身", "跌倒"]
FS0 = 100.0
SEED = 42
T_CRIT_7 = 2.3646


def feats(x, fs=FS0):
    T, K = x.shape
    f = []
    f.append(float(x.mean())); f.append(float(x.std()))
    f.append(float(x.max() - x.min()))
    sub = x.std(axis=0)
    f.append(float(sub.mean())); f.append(float(sub.max()))
    f.append(float(sub.std()))
    d = np.diff(x, axis=0)
    de = np.sqrt(np.mean(d ** 2, axis=1))
    f.append(float(de.mean())); f.append(float(de.std()))
    f.append(float(de.max())); f.append(float(np.percentile(de, 95)))
    sig = x.mean(axis=1) - x.mean()
    n = len(sig)
    power = np.abs(np.fft.rfft(sig)) ** 2
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    total = power[1:].sum() + 1e-12
    for lo, hi in [(0.1, 1), (1, 2), (2, 5), (5, 10)]:
        m = (freqs >= lo) & (freqs < hi)
        f.append(float(power[m].sum() / total))
    h = T // 2
    e1 = float(np.sqrt(np.mean(np.diff(x[:h], axis=0) ** 2)))
    e2 = float(np.sqrt(np.mean(np.diff(x[h:], axis=0) ** 2)))
    f.append(e1); f.append(e2); f.append(e2 / (e1 + 1e-6))
    f.append(float(np.sum(np.abs(np.diff(np.sign(sig))) > 0) / n))
    return f


def main():
    print("=" * 74)
    print("学习曲线实验：每类采多少条才够？")
    print("数据：ESP-Fi HAR（每人每类 10 次试次）")
    print("=" * 74)

    d = np.load(CACHE)
    X, meta = d["X"], d["meta"]
    env, subj, act, trial = (meta[:, 0], meta[:, 1], meta[:, 2], meta[:, 3])
    y = np.array([ACT_ID.index(int(a)) for a in act])

    print(f"\n[1] 提取特征（{X.shape[0]} 个样本）...")
    F = np.array([feats(x) for x in X], dtype=np.float32)
    print(f"    完成: {F.shape}")

    subjects = sorted(set(subj.tolist()))
    print(f"    受试者: {subjects}")
    print(f"    每人每类试次数: {len(set(trial.tolist()))}")

    ks = [1, 2, 3, 5, 7, 10]
    results = {k: [] for k in ks}

    print("\n[2] 逐 k 值跑 LOSO ...")
    for k in ks:
        accs, f1s = [], []
        for s in subjects:
            tr_mask = (subj != s) & (trial <= k)     # 训练：其他人，只用前 k 次
            te_mask = (subj == s)                     # 测试：留出的人，全部 10 次
            clf = RandomForestClassifier(
                n_estimators=300, class_weight="balanced",
                random_state=SEED, n_jobs=-1)
            clf.fit(F[tr_mask], y[tr_mask])
            yp = clf.predict(F[te_mask])
            accs.append(accuracy_score(y[te_mask], yp))
            f1s.append(f1_score(y[te_mask], yp, average="macro",
                                zero_division=0))
        results[k] = dict(accs=accs, f1s=f1s)
        m = np.mean(accs); sd = np.std(accs, ddof=1)
        ci = T_CRIT_7 * sd / np.sqrt(len(accs))
        n_tr = tr_mask.sum()
        n_per_cls = k * 4 * len(subjects[:-1])   # 每类训练样本（4环境 × k次 × 7人）
        print(f"    k={k:>2} 次/人/类   训练 {n_tr:>4} 条"
              f"   准确率 {m*100:6.2f}% ±{ci*100:5.2f}")

    # ---------- 画图 ----------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    ms = [np.mean(results[k]["accs"]) * 100 for k in ks]
    cis = [T_CRIT_7 * np.std(results[k]["accs"], ddof=1) /
           np.sqrt(len(results[k]["accs"])) * 100 for k in ks]
    ns = [k * 4 * 7 for k in ks]     # 每类训练条数（4环境×7人×k次）

    ax = axes[0]
    ax.errorbar(ks, ms, yerr=cis, marker="o", capsize=6, linewidth=2,
                markersize=8, color="#2E5C8A")
    for k, m, c in zip(ks, ms, cis):
        ax.annotate(f"{m:.1f}%", (k, m), textcoords="offset points",
                    xytext=(0, 12), ha="center", fontsize=9)
    ax.set_xlabel("每人每类采集次数 k")
    ax.set_ylabel("LOSO 准确率 (%)")
    ax.set_xticks(ks)
    ax.set_title("准确率 vs 采集次数\\n（误差棒 = 95% 置信区间）",
                 fontweight="bold")
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(ns, ms, marker="s", linewidth=2, markersize=8, color="#2E8B57")
    ax.set_xlabel("每类训练样本数（条）")
    ax.set_ylabel("LOSO 准确率 (%)")
    ax.set_xscale("log")
    for n, m in zip(ns, ms):
        ax.annotate(f"{n}", (n, m), textcoords="offset points",
                    xytext=(0, 12), ha="center", fontsize=8)
    ax.set_title("准确率 vs 每类训练样本数\\n（横轴对数）", fontweight="bold")
    ax.grid(alpha=0.3, which="both")

    plt.suptitle("需要采集多少数据？—— ESP-Fi HAR 学习曲线",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    out = r"F:\newwork\csi_firmware\tools\raw\learning_curve.png"
    plt.savefig(out, dpi=140, bbox_inches="tight")
    print(f"\n[3] 图已保存: {out}")

    # ---------- 结论 ----------
    print("\n" + "=" * 74)
    print("结论")
    print("=" * 74)
    base = np.mean(results[10]["accs"]) * 100
    print(f"\n{'k(次/人/类)':<14}{'每类训练条数':>14}{'准确率':>12}"
          f"{'相对k=10损失':>16}{'边际增益':>12}")
    print("-" * 74)
    prev = None
    for k in ks:
        m = np.mean(results[k]["accs"]) * 100
        n = k * 4 * 7
        loss = m - base
        gain = (m - prev) if prev is not None else float("nan")
        print(f"{k:<14}{n:>14}{m:>11.2f}%{loss:>15.2f}点"
              f"{(f'{gain:+.2f}点' if prev is not None else '—'):>12}")
        prev = m

    print("\n判读：")
    for i in range(1, len(ks)):
        d_acc = ms[i] - ms[i - 1]
        ci = np.sqrt(cis[i] ** 2 + cis[i - 1] ** 2)
        sig = "显著" if abs(d_acc) > ci else "不显著"
        print(f"  从 k={ks[i-1]} 加到 k={ks[i]}: "
              f"准确率 {d_acc:+.2f} 点（{sig}）")


if __name__ == "__main__":
    main()
