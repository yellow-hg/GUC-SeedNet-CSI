# -*- coding: utf-8 -*-
r"""
怎么到 75%？—— 两个实验

实验 1：类别数的影响
    7 类 → 3 类 → 2 类，看准确率怎么变

实验 2：特征的影响
    18 维统计特征  vs  18 维 + 时频特征

用法: python how_to_75.py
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
from sklearn.metrics import (accuracy_score, f1_score, confusion_matrix,
                             precision_recall_fscore_support)

CACHE = r"F:\newwork\refs\espfi_cache.npz"
ACT_ID = [1, 2, 3, 4, 5, 6, 7]
CN7 = {1: "跑步", 2: "行走", 3: "跳跃", 4: "蹲下", 5: "挥手", 6: "转身", 7: "跌倒"}
FS0 = 100.0
SEED = 42
T7 = 2.3646


# ============================================================
# 特征
# ============================================================
def feats_basic(x, fs=FS0):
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


def feats_tf(x, fs=FS0):
    """在基础特征之上，加时频特征（小波式分频段能量 + 子载波间相关性）"""
    T, K = x.shape
    f = list(feats_basic(x, fs))

    sig = x.mean(axis=1) - x.mean()
    n = len(sig)
    power = np.abs(np.fft.rfft(sig)) ** 2
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    total = power[1:].sum() + 1e-12

    # 更细的频段（0.1→10Hz 切 10 段）
    edges = np.linspace(0.1, 10, 11)
    for i in range(10):
        m = (freqs >= edges[i]) & (freqs < edges[i + 1])
        f.append(float(power[m].sum() / total))
    # 谱熵
    p = power[1:] / total
    f.append(float(-np.sum(p * np.log(p + 1e-12)) / np.log(len(p))))
    # 谱峰位置
    f.append(float(freqs[1:][np.argmax(power[1:])]))

    # 子载波之间的相关性（反映多径的空间一致性）
    if K > 1:
        c = np.corrcoef(x.T)
        iu = np.triu_indices(K, k=1)
        cv = c[iu]
        cv = cv[np.isfinite(cv)]
        f.append(float(np.mean(cv)) if len(cv) else 0.0)
        f.append(float(np.std(cv)) if len(cv) else 0.0)

    # 分 4 段，每段的有效值（捕捉动作的阶段变化）
    seg = T // 4
    for i in range(4):
        s = x[i * seg:(i + 1) * seg]
        f.append(float(np.sqrt(np.mean(np.diff(s, axis=0) ** 2))))

    # 自相关（动作的周期性）
    if n > 20:
        s2 = sig - sig.mean()
        ac = np.correlate(s2, s2, mode="full")[n - 1:]
        ac = ac / (ac[0] + 1e-12)
        for lag in [5, 10, 20, 50]:
            f.append(float(ac[lag]) if lag < n else 0.0)
    else:
        f.extend([0.0] * 4)

    return f


# ============================================================
# 评测
# ============================================================
def loso(F, y, subj, n_classes):
    accs, f1s = [], []
    for s in sorted(set(subj.tolist())):
        tr, te = subj != s, subj == s
        clf = RandomForestClassifier(n_estimators=300,
                                     class_weight="balanced",
                                     random_state=SEED, n_jobs=-1)
        clf.fit(F[tr], y[tr])
        yp = clf.predict(F[te])
        accs.append(accuracy_score(y[te], yp))
        f1s.append(f1_score(y[te], yp, average="macro", zero_division=0))
    m = np.mean(accs); sd = np.std(accs, ddof=1)
    ci = T7 * sd / np.sqrt(len(accs))
    return m, ci, np.mean(f1s), accs


def main():
    print("=" * 76)
    print("怎么到 75%？—— 类别数与特征的影响")
    print("=" * 76)

    d = np.load(CACHE)
    X, meta = d["X"], d["meta"]
    env, subj, act = meta[:, 0], meta[:, 1], meta[:, 2]
    print(f"\n加载 {X.shape[0]} 个样本")

    print("\n[1] 提取特征 ...")
    Fb = np.array([feats_basic(x) for x in X], dtype=np.float32)
    Ft = np.array([feats_tf(x) for x in X], dtype=np.float32)
    print(f"    基础特征 {Fb.shape[1]} 维，扩展特征 {Ft.shape[1]} 维")

    # 标签映射
    y7 = np.array([ACT_ID.index(int(a)) for a in act])

    # 3 类：移动 / 上肢动态 / 跌倒
    map3 = {1: 0, 2: 0, 6: 0,        # 跑步 行走 转身 → 移动
            3: 1, 4: 1, 5: 1,        # 跳跃 蹲下 挥手 → 动作
            7: 2}                    # 跌倒
    y3 = np.array([map3[int(a)] for a in act])

    # 2 类：跌倒 / 非跌倒
    y2 = np.array([1 if int(a) == 7 else 0 for a in act])

    tasks = [
        ("7 分类（原始）", y7, 7,
         ["跑步", "行走", "跳跃", "蹲下", "挥手", "转身", "跌倒"]),
        ("3 分类（移动/动作/跌倒）", y3, 3, ["移动类", "动作类", "跌倒"]),
        ("2 分类（跌倒/非跌倒）", y2, 2, ["非跌倒", "跌倒"]),
    ]

    print("\n[2] 跑 LOSO ...")
    results = []
    for tname, yt, nc, names in tasks:
        for fname, F in [("基础18维", Fb), ("扩展43维", Ft)]:
            m, ci, f1, accs = loso(F, yt, subj, nc)
            results.append(dict(task=tname, feat=fname, n_cls=nc,
                                acc=m, ci=ci, f1=f1, names=names, accs=accs))
            print(f"  {tname:<26} {fname:<10} "
                  f"准确率 {m*100:6.2f}% ±{ci*100:5.2f}  macro-F1 {f1:.4f}")

    # ---------- 画图 ----------
    fig, ax = plt.subplots(figsize=(12, 6))
    labels = [f"{r['task'].split('（')[0]}\n{r['feat']}" for r in results]
    accs = [r["acc"] * 100 for r in results]
    cis = [r["ci"] * 100 for r in results]
    x = np.arange(len(results))
    colors = []
    for r in results:
        if r["n_cls"] == 7:
            colors.append("#B03A2E")
        elif r["n_cls"] == 3:
            colors.append("#D2691E")
        else:
            colors.append("#2E8B57")
    ax.bar(x, accs, yerr=cis, capsize=5, color=colors, alpha=0.88)
    ax.axhline(75, color="red", linestyle="--", linewidth=2, label="75% 目标线")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("LOSO 准确率 (%)")
    ax.set_ylim(0, 100)
    for i, (a, r) in enumerate(zip(accs, results)):
        ax.text(i, a + r["ci"] * 100 + 1.5, f"{a:.1f}",
                ha="center", fontsize=9)
    ax.set_title("类别数与特征对准确率的影响（ESP-Fi HAR，LOSO 8 折）",
                 fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.25, axis="y")
    plt.tight_layout()
    out = r"F:\newwork\csi_firmware\tools\raw\how_to_75.png"
    plt.savefig(out, dpi=140, bbox_inches="tight")
    print(f"\n[3] 图已保存: {out}")

    # ---------- 汇总 ----------
    print("\n" + "=" * 76)
    print("汇总")
    print("=" * 76)
    print(f"{'任务':<26}{'特征':<12}{'准确率':>14}{'达标75%':>10}")
    print("-" * 76)
    for r in results:
        ok = "✅ 是" if r["acc"] >= 0.75 else "❌ 否"
        print(f"{r['task']:<26}{r['feat']:<12}"
              f"{r['acc']*100:>9.2f}% ±{r['ci']*100:>4.1f}{ok:>12}")

    print("\n" + "=" * 76)
    print("结论")
    print("=" * 76)
    best = max(results, key=lambda r: r["acc"])
    print(f"  最高: {best['task']} + {best['feat']} = {best['acc']*100:.2f}%")
    print()

    # 拆解各因素贡献
    base7 = [r for r in results if r["n_cls"] == 7 and r["feat"] == "基础18维"][0]
    f7 = [r for r in results if r["n_cls"] == 7 and r["feat"] == "扩展43维"][0]
    print(f"  特征从 18 维加到 43 维（7 分类）: "
          f"{(f7['acc']-base7['acc'])*100:+.2f} 点")
    for nc in [3, 2]:
        b = [r for r in results if r["n_cls"] == nc
             and r["feat"] == "基础18维"][0]
        e = [r for r in results if r["n_cls"] == nc
             and r["feat"] == "扩展43维"][0]
        print(f"  类别从 7 减到 {nc}（基础特征）: "
              f"{(b['acc']-base7['acc'])*100:+.2f} 点")
        print(f"  类别 {nc} + 扩展特征: {(e['acc']-base7['acc'])*100:+.2f} 点")


if __name__ == "__main__":
    main()
