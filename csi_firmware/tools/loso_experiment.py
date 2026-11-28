# -*- coding: utf-8 -*-
r"""
严谨实验：采样率对动作识别的影响（带误差范围）

数据集: ESP-Fi HAR 全量 2240 样本
        4 环境 × 8 受试者 × 7 动作 × 10 试次，完全均衡

验证方式:
    A. LOSO（留一受试者）8 折 —— 训练 7 人 / 测试 1 人
注：ESP-Fi HAR 的官方协议是**受试者不交叉的 train/test split**（无验证集、按训练精度选最优模型）；本文件中出现的 LOSO 8 折是**本项目自行构造**的划分，不是该数据集官方评估设置。
    B. 跨环境 4 折 —— 训练 3 个环境 / 测试 1 个环境

对比条件:
    100Hz / 50Hz / 20Hz / 10Hz
    两种降采样方式: 纯抽取(pure) vs 块平均(avg)

输出:
    每折指标 → 均值 ± 标准差 和 95% 置信区间
    配对差值检验（同一折上比较，消除折间差异）

用法: python loso_experiment.py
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
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from scipy import stats

CACHE = r"F:\newwork\refs\espfi_cache.npz"

ACT_ID = [1, 2, 3, 4, 5, 6, 7]
ACT_NAME = {1: "跑步", 2: "行走", 3: "跳跃", 4: "蹲下",
            5: "挥手", 6: "转身", 7: "跌倒"}
CN = [ACT_NAME[a] for a in ACT_ID]
I_FALL = ACT_ID.index(7)

FS0 = 100.0
T_CRIT_7 = 2.3646   # t(0.975, df=7)
T_CRIT_3 = 3.1824   # t(0.975, df=3)


def decimate_pure(x, factor):
    return x[::factor]


def decimate_avg(x, factor):
    if factor <= 1:
        return x
    T = x.shape[0]
    n = T // factor
    return x[:n * factor].reshape(n, factor, -1).mean(axis=1)


def feats(x, fs):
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
    sig = x.mean(axis=1)
    sig = sig - sig.mean()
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
    f.append(e1)
    f.append(e2)
    f.append(e2 / (e1 + 1e-6))
    f.append(float(np.sum(np.abs(np.diff(np.sign(sig))) > 0) / n))
    return f


def build_features(X, factor, method):
    fs = FS0 / factor
    fn = decimate_pure if method == "pure" else decimate_avg
    return np.array([feats(fn(x, factor), fs) for x in X], dtype=np.float32)


def metrics_of(yte, yp):
    acc = accuracy_score(yte, yp)
    f1m = f1_score(yte, yp, average="macro", zero_division=0)
    # 注意：y 的取值是 0..6（ACT_ID 的下标），不是 1..7
    cm = confusion_matrix(yte, yp, labels=list(range(len(ACT_ID))))
    tp = cm[I_FALL, I_FALL]
    fn_ = cm[I_FALL, :].sum() - tp
    fp = cm[:, I_FALL].sum() - tp
    tn = cm.sum() - tp - fn_ - fp
    rec = tp / (tp + fn_) if (tp + fn_) else 0
    prec = tp / (tp + fp) if (tp + fp) else 0
    f1f = 2 * prec * rec / (prec + rec) if (prec + rec) else 0
    fpr = fp / (fp + tn) if (fp + tn) else 0
    return dict(acc=acc, f1=f1m, fall_rec=rec, fall_prec=prec,
                fall_f1=f1f, fall_fpr=fpr, cm=cm)


def summarize(vals, tcrit):
    v = np.array(vals)
    m = v.mean()
    s = v.std(ddof=1)
    ci = tcrit * s / np.sqrt(len(v))
    return m, s, ci


def main():
    print("=" * 80)
    print("严谨实验：采样率对 WiFi CSI 动作识别的影响")
    print("数据：ESP-Fi HAR 全量 2240 样本（4 环境 × 8 受试者 × 7 动作）")
    print("=" * 80)

    d = np.load(CACHE)
    X, meta = d["X"], d["meta"]
    env, subj, act = meta[:, 0], meta[:, 1], meta[:, 2]
    print(f"\n加载完成：{X.shape[0]} 样本，{X.shape[1]} 帧 × {X.shape[2]} 子载波")
    print(f"原始采样率 {FS0:.0f} Hz → 每段 {X.shape[1]/FS0:.1f} 秒")

    # 类别标签 0-6
    y = np.array([ACT_ID.index(int(a)) for a in act])

    conds = [(1, "100 Hz"), (2, "50 Hz"), (5, "20 Hz"), (10, "10 Hz")]
    methods = ["avg", "pure"]

    all_res = {}

    for method in methods:
        print("\n" + "=" * 80)
        print(f"降采样方式：{'块平均（含抗混叠滤波）' if method=='avg' else '纯抽取（无滤波）'}")
        print("=" * 80)

        fold_res = {}     # cond -> list of dict

        # ---------- A. LOSO ----------
        print("\n[A] LOSO 留一受试者 8 折")
        for cidx, (factor, clabel) in enumerate(conds):
            fold_res[clabel] = []
        for s in sorted(set(subj.tolist())):
            tr = subj != s
            te = subj == s
            for factor, clabel in conds:
                Ftr = build_features(X[tr], factor, method)
                Fte = build_features(X[te], factor, method)
                clf = RandomForestClassifier(
                    n_estimators=300, class_weight="balanced",
                    random_state=42, n_jobs=-1)
                clf.fit(Ftr, y[tr])
                yp = clf.predict(Fte)
                fold_res[clabel].append(metrics_of(y[te], yp))
            print(f"  受试者 {s} 完成（测试 {te.sum()} 个样本）")

        # 汇总
        print(f"\n{'条件':<10}{'准确率':>22}{'macro-F1':>20}{'跌倒F1':>20}{'跌倒误报':>14}")
        print("-" * 88)
        summary_loso = {}
        for factor, clabel in conds:
            rs = fold_res[clabel]
            acc_m, acc_s, acc_ci = summarize([r["acc"] for r in rs], T_CRIT_7)
            f1_m, f1_s, f1_ci = summarize([r["f1"] for r in rs], T_CRIT_7)
            ff_m, ff_s, ff_ci = summarize([r["fall_f1"] for r in rs], T_CRIT_7)
            fp_m = np.mean([r["fall_fpr"] for r in rs])
            summary_loso[clabel] = dict(acc=acc_m, acc_ci=acc_ci,
                                        f1=f1_m, f1_ci=f1_ci,
                                        fall_f1=ff_m, fall_ci=ff_ci,
                                        fpr=fp_m, folds=rs)
            print(f"{clabel:<10}"
                  f"{acc_m*100:>10.2f}% ±{acc_ci*100:>5.2f}"
                  f"{f1_m:>13.4f} ±{f1_ci:>4.3f}"
                  f"{ff_m:>13.3f} ±{ff_ci:>4.3f}"
                  f"{fp_m:>14.3f}")

        # 配对差值
        print(f"\n  配对差值（相对 100 Hz，同一折上比较，8 折的均值 ± 95%CI）")
        base = fold_res["100 Hz"]
        for factor, clabel in conds[1:]:
            cur = fold_res[clabel]
            d_acc = [(c["acc"] - b["acc"]) * 100 for c, b in zip(cur, base)]
            d_f1 = [c["f1"] - b["f1"] for c, b in zip(cur, base)]
            d_ff = [c["fall_f1"] - b["fall_f1"] for c, b in zip(cur, base)]
            am, _, aci = summarize(d_acc, T_CRIT_7)
            fm, _, fci = summarize(d_f1, T_CRIT_7)
            gm, _, gci = summarize(d_ff, T_CRIT_7)
            # 配对 t 检验
            _, p_acc = stats.ttest_rel([c["acc"] for c in cur],
                                       [b["acc"] for b in base])
            sig = "显著" if p_acc < 0.05 else "不显著"
            print(f"    {clabel:<8} 准确率 {am:+6.2f} ±{aci:5.2f} 点 (p={p_acc:.3f} {sig})"
                  f"   macroF1 {fm:+.4f} ±{fci:.4f}"
                  f"   跌倒F1 {gm:+.3f} ±{gci:.3f}")

        all_res[method] = dict(summary=summary_loso, folds=fold_res)

    # ---------- B. 跨环境 ----------
    print("\n" + "=" * 80)
    print("[B] 跨环境 4 折（训练 3 个环境，测试第 4 个）")
    print("=" * 80)
    cross = {}
    for factor, clabel in conds:
        vals = []
        for e in sorted(set(env.tolist())):
            tr = env != e
            te = env == e
            Ftr = build_features(X[tr], factor, "avg")
            Fte = build_features(X[te], factor, "avg")
            clf = RandomForestClassifier(n_estimators=300,
                                         class_weight="balanced",
                                         random_state=42, n_jobs=-1)
            clf.fit(Ftr, y[tr])
            yp = clf.predict(Fte)
            vals.append(metrics_of(y[te], yp))
        m, s, ci = summarize([v["acc"] for v in vals], T_CRIT_3)
        ffm, _, ffci = summarize([v["fall_f1"] for v in vals], T_CRIT_3)
        cross[clabel] = dict(acc=m, acc_ci=ci, fall_f1=ffm, fall_ci=ffci)
        print(f"  {clabel:<8} 准确率 {m*100:6.2f}% ±{ci*100:5.2f}   "
              f"跌倒F1 {ffm:.3f} ±{ffci:.3f}")

    # ---------- 画图 ----------
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    labels = [c for _, c in conds]
    x = np.arange(len(labels))

    for row, method in enumerate(methods):
        sm = all_res[method]["summary"]
        accs = [sm[c]["acc"] * 100 for c in labels]
        cis = [sm[c]["acc_ci"] * 100 for c in labels]
        ffs = [sm[c]["fall_f1"] for c in labels]
        fcis = [sm[c]["fall_ci"] for c in labels]

        ax = axes[row, 0]
        ax.bar(x, accs, yerr=cis, capsize=6, color="#2E5C8A", alpha=0.85)
        ax.set_xticks(x); ax.set_xticklabels(labels)
        ax.set_ylabel("准确率 (%)")
        ax.set_title(f"LOSO 准确率（{'块平均' if method=='avg' else '纯抽取'}降采样）"
                     f"\n误差棒 = 95% 置信区间", fontweight="bold")
        ax.grid(alpha=0.25, axis="y")

        ax = axes[row, 1]
        ax.bar(x, ffs, yerr=fcis, capsize=6, color="#B03A2E", alpha=0.85)
        ax.set_xticks(x); ax.set_xticklabels(labels)
        ax.set_ylabel("跌倒 F1"); ax.set_ylim(0, 1)
        ax.set_title(f"跌倒检测 F1（{'块平均' if method=='avg' else '纯抽取'}）"
                     f"\n误差棒 = 95% 置信区间", fontweight="bold")
        ax.grid(alpha=0.25, axis="y")

    plt.suptitle("采样率对动作识别的影响（ESP-Fi HAR 2240 样本，LOSO 8 折）",
                 fontsize=15, fontweight="bold")
    plt.tight_layout()
    out = r"F:\newwork\csi_firmware\tools\raw\loso_sampling_rate.png"
    plt.savefig(out, dpi=140, bbox_inches="tight")
    print(f"\n图已保存: {out}")

    # ---------- 结论 ----------
    print("\n" + "=" * 80)
    print("最终结论")
    print("=" * 80)
    for method in methods:
        sm = all_res[method]["summary"]
        b = sm["100 Hz"]
        print(f"\n[{ '块平均' if method=='avg' else '纯抽取' }]")
        for factor, clabel in conds[1:]:
            c = sm[clabel]
            da = (c["acc"] - b["acc"]) * 100
            significant = abs(da) > (c["acc_ci"] + b["acc_ci"]) * 100
            print(f"  {clabel:<8} 准确率变化 {da:+6.2f} 点"
                  f"  {'（超出置信区间，显著）' if significant else '（在置信区间内，不显著）'}")


if __name__ == "__main__":
    main()
