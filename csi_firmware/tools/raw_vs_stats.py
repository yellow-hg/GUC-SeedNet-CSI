# -*- coding: utf-8 -*-
r"""
关键测试：原始时序信息 vs 统计特征

问题: 我们的 18 维统计特征丢了时序结构吗？
     如果保留原始序列（PCA 降维后）能显著提升，说明该上深度学习。

做法:
    对比 4 种特征方案，都做 LOSO 8 折，任务 = 跌倒二分类
    A. 18 维统计特征
    B. 原始序列降采样 + PCA(150)
    C. A + B 拼接
    D. 每子载波的自相关特征

指标: 准确率 / 平衡准确率 / F1 / ROC-AUC  ← 重点看 AUC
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

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                             balanced_accuracy_score)

CACHE = r"F:\newwork\refs\espfi_cache.npz"
FS0 = 100.0
SEED = 42
T7 = 2.3646


def feats_stats(x, fs=FS0):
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


def feats_acf(x):
    """每 4 个子载波一组，算自相关特征"""
    T, K = x.shape
    out = []
    step = max(1, K // 8)
    for k in range(0, K, step):
        s = x[:, k] - x[:, k].mean()
        n = len(s)
        if n <= 0:
            continue
        ac = np.correlate(s, s, mode="full")[n - 1:]
        ac = ac / (ac[0] + 1e-12)
        for lag in [3, 5, 10, 20, 40]:
            out.append(float(ac[lag]) if lag < n else 0.0)
    return out


def evaluate(F, y, subj, name):
    accs, bals, f1s, aucs = [], [], [], []
    for s in sorted(set(subj.tolist())):
        tr, te = subj != s, subj == s
        clf = RandomForestClassifier(n_estimators=300,
                                     class_weight="balanced",
                                     random_state=SEED, n_jobs=-1)
        clf.fit(F[tr], y[tr])
        p = clf.predict_proba(F[te])[:, 1]
        yp = (p >= 0.5).astype(int)
        accs.append(accuracy_score(y[te], yp))
        bals.append(balanced_accuracy_score(y[te], yp))
        f1s.append(f1_score(y[te], yp, zero_division=0))
        try:
            aucs.append(roc_auc_score(y[te], p))
        except Exception:
            aucs.append(0.5)
    def s_(v):
        a = np.array(v)
        return a.mean(), T7 * a.std(ddof=1) / np.sqrt(len(a))
    am, ac = s_(accs); bm, bc = s_(bals)
    fm, _ = s_(f1s); um, uc = s_(aucs)
    print(f"  {name:<26} 准确率 {am*100:5.1f}%  平衡准确率 {bm*100:5.1f}%"
          f"  F1 {fm:.3f}  AUC {um:.3f} ±{uc:.3f}")
    return dict(name=name, acc=am, bal=bm, f1=fm, auc=um, auc_ci=uc,
                acc_ci=ac, bal_ci=bc)


def main():
    print("=" * 84)
    print("关键测试：原始时序信息 vs 统计特征（任务 = 跌倒二分类，LOSO 8 折）")
    print("=" * 84)

    d = np.load(CACHE)
    X, meta = d["X"], d["meta"]
    subj, act = meta[:, 1], meta[:, 2]
    y = np.array([1 if int(a) == 7 else 0 for a in act])
    print(f"\n{len(y)} 样本，跌倒 {y.sum()} 个（{y.mean()*100:.1f}%）")
    print(f"⚠️ 全判'非跌倒'的基准准确率 = {(1-y.mean())*100:.1f}%")

    print("\n[1] 构造四种特征 ...")
    F_stat = np.array([feats_stats(x) for x in X], dtype=np.float32)
    print(f"    A 统计特征     {F_stat.shape}")

    # B: 原始序列降采样
    Xd = X[:, ::10, :]                     # 950 → 95 帧
    F_raw_flat = Xd.reshape(len(X), -1).astype(np.float32)
    print(f"    B 原始序列降采样 {F_raw_flat.shape}（95 帧 × 52 子载波）")

    F_acf = np.array([feats_acf(x) for x in X], dtype=np.float32)
    print(f"    C 自相关特征   {F_acf.shape}")

    print("\n[2] 逐方案 LOSO ...")
    res = []
    res.append(evaluate(F_stat, y, subj, "A 统计特征(18维)"))
    res.append(evaluate(F_acf, y, subj, "C 自相关特征"))

    # B: 先全量 PCA
    print("\n    B 正在做 PCA ...")
    sc = StandardScaler().fit(F_raw_flat)
    pca = PCA(n_components=150, random_state=SEED)
    F_pca = pca.fit_transform(sc.transform(F_raw_flat)).astype(np.float32)
    ev = pca.explained_variance_ratio_.sum()
    print(f"    B 原始序列 PCA 150 维（解释方差 {ev*100:.1f}%）")
    res.append(evaluate(F_pca, y, subj, "B 原始序列PCA(150维)"))

    # D: 拼接
    F_cat = np.hstack([F_stat, F_pca])
    res.append(evaluate(F_cat, y, subj, "D 统计+PCA拼接"))

    # ---------- 画图 ----------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    names = [r["name"] for r in res]
    x = np.arange(len(names))

    ax = axes[0]
    accs = [r["acc"] * 100 for r in res]
    bals = [r["bal"] * 100 for r in res]
    ax.bar(x - 0.2, accs, 0.4, label="准确率", color="#5D6D7E", alpha=0.85)
    ax.bar(x + 0.2, bals, 0.4, label="平衡准确率", color="#2E8B57", alpha=0.85)
    ax.axhline(85.7, color="red", linestyle="--", linewidth=1.5,
               label="全判非跌倒基准 85.7%")
    ax.axhline(75, color="orange", linestyle=":", linewidth=1.5,
               label="75% 目标")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=15, ha="right", fontsize=8)
    ax.set_ylabel("%"); ax.set_ylim(0, 100)
    ax.set_title("准确率 vs 平衡准确率（看清真相）", fontweight="bold")
    ax.legend(fontsize=8); ax.grid(alpha=0.25, axis="y")

    ax = axes[1]
    aucs = [r["auc"] for r in res]
    cis = [r["auc_ci"] for r in res]
    ax.bar(x, aucs, yerr=cis, capsize=5, color="#2E5C8A", alpha=0.88)
    ax.axhline(0.75, color="orange", linestyle=":", linewidth=1.5,
               label="AUC 0.75 参考线")
    ax.axhline(0.5, color="red", linestyle="--", linewidth=1.2,
               label="随机猜测 0.5")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=15, ha="right", fontsize=8)
    ax.set_ylabel("ROC-AUC"); ax.set_ylim(0, 1)
    for i, (a, r) in enumerate(zip(aucs, res)):
        ax.text(i, a + r["auc_ci"] + 0.02, f"{a:.3f}", ha="center", fontsize=9)
    ax.set_title("ROC-AUC —— 真实检测能力", fontweight="bold")
    ax.legend(fontsize=8); ax.grid(alpha=0.25, axis="y")

    plt.tight_layout()
    out = r"F:\newwork\csi_firmware\tools\raw\raw_vs_stats.png"
    plt.savefig(out, dpi=140, bbox_inches="tight")
    print(f"\n[3] 图已保存: {out}")

    print("\n" + "=" * 84)
    print("结论")
    print("=" * 84)
    base = res[0]
    for r in res[1:]:
        print(f"  {r['name']:<26} vs 统计特征: "
              f"准确率 {(r['acc']-base['acc'])*100:+6.2f} 点, "
              f"平衡准确率 {(r['bal']-base['bal'])*100:+6.2f} 点, "
              f"AUC {r['auc']-base['auc']:+.3f}")


if __name__ == "__main__":
    main()
