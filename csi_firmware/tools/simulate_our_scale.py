# -*- coding: utf-8 -*-
r"""
直接模拟「我们周三的采集规模」，回答：252 条够不够？

做法：
    把 ESP-Fi HAR 裁成和我们一样的条件，跑 LOSO，看准确率。
    然后逐步加数据，看每一维（次数 / 人数 / 环境数）的收益。

对照配置：
    A. 1环境 × 6人 × 5次    ← 我们的计划（每类 25 条训练）
    B. 1环境 × 6人 × 10次   ← 每类训练翻倍（每类 50 条）
    C. 2环境 × 6人 × 5次    ← 换环境而不加次数（每类 50 条）
    D. 4环境 × 8人 × 10次   ← ESP-Fi 全量（每类 280 条）

用法: python simulate_our_scale.py
"""
import itertools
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
FS0 = 100.0
SEED = 42
T_CRIT = {6: 2.5706, 5: 2.5706, 7: 2.3646}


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


def run_config(F, y, env, subj, trial, subj_list, env_list, k_trial,
               test_trials=None):
    """
    subj_list: 参与的人数（从 8 个里取前 n 个）
    env_list : 参与的环境（从 4 个里取前 m 个）
    k_trial  : 训练时每人每类用前 k 次
    test_trials: 测试时用前几次（None = 全部 10 次）
    """
    accs, f1s, n_train = [], [], 0
    for s in subj_list:
        tr = np.isin(subj, [x for x in subj_list if x != s]) & \
             np.isin(env, env_list) & (trial <= k_trial)
        te = (subj == s) & np.isin(env, env_list)
        if test_trials is not None:
            te = te & (trial <= test_trials)
        if tr.sum() < 10 or te.sum() < 10:
            continue
        n_train = tr.sum()
        clf = RandomForestClassifier(n_estimators=300,
                                     class_weight="balanced",
                                     random_state=SEED, n_jobs=-1)
        clf.fit(F[tr], y[tr])
        yp = clf.predict(F[te])
        accs.append(accuracy_score(y[te], yp))
        f1s.append(f1_score(y[te], yp, average="macro", zero_division=0))
    if not accs:
        return None
    df = len(accs) - 1
    tc = T_CRIT.get(df, 2.5)
    m = np.mean(accs); sd = np.std(accs, ddof=1)
    ci = tc * sd / np.sqrt(len(accs))
    return dict(acc=m, ci=ci, f1=np.mean(f1s), n_folds=len(accs),
                n_train=n_train, accs=accs)


def main():
    print("=" * 78)
    print("模拟「我们的采集规模」：252 条够不够？")
    print("=" * 78)

    d = np.load(CACHE)
    X, meta = d["X"], d["meta"]
    env, subj, act, trial = (meta[:, 0], meta[:, 1], meta[:, 2], meta[:, 3])
    y = np.array([ACT_ID.index(int(a)) for a in act])

    print(f"\n[1] 提取特征（{X.shape[0]} 条）...")
    F = np.array([feats(x) for x in X], dtype=np.float32)
    print(f"    完成: {F.shape}")

    configs = [
        ("A 我们的计划：1环境×6人×5次", [1, 2, 3, 4, 5, 6], [1], 5),
        ("B 只加次数：1环境×6人×8次", [1, 2, 3, 4, 5, 6], [1], 8),
        ("C 只加次数：1环境×6人×10次", [1, 2, 3, 4, 5, 6], [1], 10),
        ("D 只加环境：2环境×6人×5次", [1, 2, 3, 4, 5, 6], [1, 2], 5),
        ("E 只加环境：4环境×6人×5次", [1, 2, 3, 4, 5, 6], [1, 2, 3, 4], 5),
        ("F 加人数：1环境×8人×5次", [1, 2, 3, 4, 5, 6, 7, 8], [1], 5),
        ("G 全都要：4环境×8人×10次（ESP-Fi全量）",
         [1, 2, 3, 4, 5, 6, 7, 8], [1, 2, 3, 4], 10),
    ]

    print("\n[2] 逐配置跑 LOSO ...")
    results = []
    for name, sl, el, kt in configs:
        print(f"\n  {name}")
        r = run_config(F, y, env, subj, trial, sl, el, kt)
        if r is None:
            print("    数据不足，跳过")
            continue
        per_cls = r["n_train"] / len(ACT_ID)
        results.append(dict(name=name, **r, per_cls=per_cls))
        print(f"    训练 {r['n_train']:>4} 条（每类 {per_cls:.0f} 条），"
              f"{r['n_folds']} 折")
        print(f"    准确率 {r['acc']*100:6.2f}% ±{r['ci']*100:5.2f}"
              f"   macro-F1 {r['f1']:.4f}")

    # 测试集固定为全部 10 次，但 A/B/C 训练用的 k 不同；
    # 为了公平，再跑一遍：测试集也用前 k 次（模拟"我们只采 5 次"）
    print("\n[3] 追加：测试集也只用 5 次（完全模拟我们的规格）")
    extra = []
    for name, sl, el, kt in [
        ("A' 完整模拟：训练5次/测试5次", [1, 2, 3, 4, 5, 6], [1], 5),
        ("C' 完整模拟：训练10次/测试5次", [1, 2, 3, 4, 5, 6], [1], 10),
    ]:
        r = run_config(F, y, env, subj, trial, sl, el,
                       kt if "C'" not in name else 10, test_trials=5)
        if r:
            per_cls = r["n_train"] / len(ACT_ID)
            print(f"  {name}: 训练 {r['n_train']} 条（每类 {per_cls:.0f}）"
                  f"  →  {r['acc']*100:.2f}% ±{r['ci']*100:.2f}")
            extra.append(dict(name=name, **r, per_cls=per_cls))

    # ---------- 汇总表 ----------
    print("\n" + "=" * 78)
    print("汇总")
    print("=" * 78)
    print(f"{'配置':<40}{'每类训练':>10}{'准确率':>14}")
    print("-" * 78)
    for r in results:
        print(f"{r['name']:<40}{r['per_cls']:>10.0f}"
              f"{r['acc']*100:>10.2f}% ±{r['ci']*100:>4.1f}")

    # ---------- 画图 ----------
    fig, ax = plt.subplots(figsize=(13, 6))
    names = [r["name"].split("：")[0] for r in results]
    accs = [r["acc"] * 100 for r in results]
    cis = [r["ci"] * 100 for r in results]
    x = np.arange(len(names))
    colors = ["#B03A2E", "#D2691E", "#D2691E", "#2E8B57", "#2E8B57",
              "#8E44AD", "#2E5C8A"][:len(names)]
    ax.bar(x, accs, yerr=cis, capsize=6, color=colors, alpha=0.88)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("LOSO 准确率 (%)")
    ax.set_ylim(0, 70)
    for i, (a, r) in enumerate(zip(accs, results)):
        ax.text(i, a + r["ci"] * 100 + 1, f"{a:.1f}", ha="center", fontsize=9)
    ax.set_title("不同采集规模的预期准确率（ESP-Fi HAR 模拟，误差棒 = 95%CI）",
                 fontsize=13, fontweight="bold")
    ax.grid(alpha=0.25, axis="y")
    plt.tight_layout()
    out = r"F:\newwork\csi_firmware\tools\raw\simulate_our_scale.png"
    plt.savefig(out, dpi=140, bbox_inches="tight")
    print(f"\n图已保存: {out}")

    # ---------- 分维度收益 ----------
    print("\n" + "=" * 78)
    print("各维度加数据的收益（相对方案 A）")
    print("=" * 78)
    if results:
        base = results[0]
        for r in results[1:]:
            da = (r["acc"] - base["acc"]) * 100
            ci = np.sqrt(r["ci"] ** 2 + base["ci"] ** 2) * 100
            sig = "显著" if abs(da) > ci else "不显著"
            print(f"  {r['name']:<40} {da:+6.2f} 点"
                  f"  (±{ci:.1f}, {sig})")


if __name__ == "__main__":
    main()
