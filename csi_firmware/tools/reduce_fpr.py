# -*- coding: utf-8 -*-
r"""
跌倒检测的误报率优化
目标：在保持高召回的前提下，把误报率压下来

方法：
    1. 阈值扫描（不用默认 0.5）
    2. 时间平滑（连续 N 个窗口投票）
    3. 找最佳工作点

用法: python reduce_fpr.py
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
from sklearn.metrics import roc_curve, auc, confusion_matrix

CACHE = r"F:\newwork\refs\espfi_cache.npz"
FS0 = 100.0
SEED = 42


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
    print("跌倒检测：误报率优化")
    print("任务：二分类（跌倒 / 非跌倒），LOSO 8 折")
    print("=" * 74)

    d = np.load(CACHE)
    X, meta = d["X"], d["meta"]
    subj, act = meta[:, 1], meta[:, 2]
    y = np.array([1 if int(a) == 7 else 0 for a in act])

    print(f"\n[1] 提特征（{len(y)} 个样本，跌倒 {y.sum()} 个）")
    F = np.array([feats(x) for x in X], dtype=np.float32)

    # ---------- 收集所有折的预测概率 ----------
    print("\n[2] LOSO 收集预测概率 ...")
    all_p, all_y = [], []
    for s in sorted(set(subj.tolist())):
        tr, te = subj != s, subj == s
        clf = RandomForestClassifier(n_estimators=400,
                                     class_weight="balanced",
                                     random_state=SEED, n_jobs=-1)
        clf.fit(F[tr], y[tr])
        p = clf.predict_proba(F[te])[:, 1]
        all_p.append(p)
        all_y.append(y[te])
    P = np.concatenate(all_p)
    Y = np.concatenate(all_y)

    fpr, tpr, thr = roc_curve(Y, P)
    roc_auc = auc(fpr, tpr)
    print(f"    ROC-AUC = {roc_auc:.4f}")

    # ---------- 阈值扫描 ----------
    print("\n[3] 阈值扫描（找最佳工作点）")
    print(f"{'阈值':>8}{'召回率TPR':>12}{'误报率FPR':>12}"
          f"{'精确率':>10}{'F1':>8}{'准确率':>10}")
    print("-" * 62)

    rows = []
    for t in [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75]:
        yp = (P >= t).astype(int)
        cm = confusion_matrix(Y, yp, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        rec = tp / (tp + fn) if (tp + fn) else 0
        fprv = fp / (fp + tn) if (fp + tn) else 0
        prec = tp / (tp + fp) if (tp + fp) else 0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0
        acc = (tp + tn) / cm.sum()
        rows.append(dict(t=t, rec=rec, fpr=fprv, prec=prec, f1=f1, acc=acc))
        print(f"{t:>8.2f}{rec:>12.3f}{fprv:>12.3f}"
              f"{prec:>10.3f}{f1:>8.3f}{acc:>10.3f}")

    # 三种目标下的最优阈值
    print("\n[4] 按不同需求选工作点")

    def pick(cond, desc):
        cand = [r for r in rows if cond(r)]
        if not cand:
            print(f"    {desc}: 无满足条件的阈值")
            return None
        best = max(cand, key=lambda r: r["f1"])
        print(f"    {desc}: 阈值={best['t']:.2f}  "
              f"召回={best['rec']:.3f}  误报={best['fpr']:.3f}  "
              f"F1={best['f1']:.3f}  准确率={best['acc']:.3f}")
        return best

    b1 = pick(lambda r: r["rec"] >= 0.90, "召回 ≥90%（宁可误报，不漏报）")
    b2 = pick(lambda r: r["fpr"] <= 0.10, "误报 ≤10%")
    b3 = pick(lambda r: r["fpr"] <= 0.05, "误报 ≤5%")
    b4 = pick(lambda r: True, "综合 F1 最优")

    # ---------- 时间平滑 ----------
    print("\n[5] 时间平滑（连续 N 个窗口都判跌倒才报）")
    print("    原理：真实跌倒会持续影响多个窗口，偶发噪声不会")

    # 按折内顺序重建序列
    seqs = []
    off = 0
    for s in sorted(set(subj.tolist())):
        mask = (subj == s)
        n = mask.sum()
        seqs.append((P[off:off + n], Y[off:off + n]))
        off += n

    for base_t in [0.5, 0.6]:
        base = [r for r in rows if abs(r["t"] - base_t) < 1e-6][0]
        line = f"    阈值 {base_t:.1f}（单窗口召回 {base['rec']:.2f} "
        line += f"误报 {base['fpr']:.2f}）"
        print(f"\n  {line}")
        for N in [2, 3, 4, 5]:
            tp_all = fn_all = fp_all = tn_all = 0
            for p, yy in seqs:
                pred = (p >= base_t).astype(int)
                # 滑动 N 窗口投票
                if len(pred) >= N:
                    conv = np.convolve(pred, np.ones(N, dtype=int),
                                       mode="valid")
                    sm = (conv >= N).astype(int)
                    # 用平滑后的序列对齐原始长度（末尾补齐）
                    sm_full = np.zeros_like(pred)
                    sm_full[N - 1:] = sm
                    pred = sm_full
                for i in range(len(yy)):
                    if yy[i] == 1:
                        if pred[i] == 1: tp_all += 1
                        else: fn_all += 1
                    else:
                        if pred[i] == 1: fp_all += 1
                        else: tn_all += 1
            rec = tp_all / (tp_all + fn_all) if (tp_all + fn_all) else 0
            fprv = fp_all / (fp_all + tn_all) if (fp_all + tn_all) else 0
            prec = tp_all / (tp_all + fp_all) if (tp_all + fp_all) else 0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0
            print(f"      连续 {N} 窗口: 召回 {rec:.3f}  "
                  f"误报 {fprv:.3f}  F1 {f1:.3f}")

    # ---------- 画图 ----------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    ax = axes[0]
    ax.plot(fpr, tpr, linewidth=2.5, color="#2E5C8A",
            label=f"ROC (AUC={roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", alpha=0.5)
    ax.scatter([r["fpr"] for r in rows], [r["rec"] for r in rows],
               c="red", s=35, zorder=5, label="阈值 0.30~0.75")
    ax.set_xlabel("误报率 FPR")
    ax.set_ylabel("召回率 TPR")
    ax.set_title("跌倒检测 ROC 曲线（LOSO 8 折合并）", fontweight="bold")
    ax.legend(); ax.grid(alpha=0.3)

    ax = axes[1]
    ts = [r["t"] for r in rows]
    ax.plot(ts, [r["rec"] for r in rows], "o-", label="召回率", linewidth=2)
    ax.plot(ts, [r["fpr"] for r in rows], "s-", label="误报率", linewidth=2)
    ax.plot(ts, [r["f1"] for r in rows], "^-", label="F1", linewidth=2)
    ax.set_xlabel("判决阈值")
    ax.set_ylabel("指标值")
    ax.set_title("不同阈值下的召回 / 误报 / F1", fontweight="bold")
    ax.legend(); ax.grid(alpha=0.3)

    plt.tight_layout()
    out = r"F:\newwork\csi_firmware\tools\raw\fpr_optimization.png"
    plt.savefig(out, dpi=140, bbox_inches="tight")
    print(f"\n[6] 图已保存: {out}")

    print("\n" + "=" * 74)
    print("结论")
    print("=" * 74)
    print(f"  ROC-AUC = {roc_auc:.4f}（越接近 1 越好）")
    if b4:
        print(f"  默认阈值 0.5 时: 召回 {[r for r in rows if r['t']==0.50][0]['rec']:.3f}"
              f"  误报 {[r for r in rows if r['t']==0.50][0]['fpr']:.3f}")
    if b1:
        print(f"  要高召回(≥90%): 阈值降到 {b1['t']:.2f}，"
              f"代价是误报升到 {b1['fpr']:.3f}")


if __name__ == "__main__":
    main()
