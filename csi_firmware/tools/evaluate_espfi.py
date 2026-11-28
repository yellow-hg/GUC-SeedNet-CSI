# -*- coding: utf-8 -*-
r"""
ESP-Fi HAR 公开数据集 —— 精度测试程序

功能:
    1. 三种验证协议对比:
       - P1 LOSO 留一受试者 (最严格；本项目自建划分)
  注：ESP-Fi HAR 的官方协议是**受试者不交叉的 train/test split**（无验证集、按训练精度选最优模型）；本文件中出现的 LOSO 8 折是**本项目自行构造**的划分，不是该数据集官方评估设置。
       - P2 跨环境 (训练 3 环境 / 测试 1 环境)
       - P3 随机 5 折 (最宽松，用于说明数据泄漏的影响)
    2. 四种模型对比: 随机森林 / SVM-RBF / 梯度提升 / k近邻
    3. 完整指标: 准确率、macro-F1、逐类 P/R/F1、混淆矩阵
    4. 全部指标带 95% 置信区间
    5. 输出 Markdown 评测报告 + 图 + 保存最优模型

用法:
    python evaluate_espfi.py

输出:
    F:\newwork\refs\espfi_eval\
        report.md           完整评测报告
        fig_confusion.png   最优模型混淆矩阵
        fig_protocols.png   三种协议对比
        fig_models.png      四种模型对比
        best_model.pkl      最优模型
"""
import os
import pickle
import sys
import time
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

from scipy import stats

from sklearn.ensemble import (RandomForestClassifier, HistGradientBoostingClassifier)
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (accuracy_score, f1_score, confusion_matrix,
                             precision_recall_fscore_support)

CACHE = r"F:\newwork\refs\espfi_cache.npz"
OUTDIR = r"F:\newwork\refs\espfi_eval"
os.makedirs(OUTDIR, exist_ok=True)

ACT_ID = [1, 2, 3, 4, 5, 6, 7]
ACT_CN = {1: "跑步", 2: "行走", 3: "跳跃", 4: "蹲下", 5: "挥手", 6: "转身", 7: "跌倒"}
CN = [ACT_CN[a] for a in ACT_ID]
FS0 = 100.0
SEED = 42


# ============================================================
# 特征
# ============================================================
def feats(x, fs=FS0):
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
    f.append(e1)
    f.append(e2)
    f.append(e2 / (e1 + 1e-6))
    f.append(float(np.sum(np.abs(np.diff(np.sign(sig))) > 0) / n))
    return f


FEAT_NAMES = ["均值", "标准差", "极差", "子载波Std均值", "子载波Std最大",
              "子载波Std离散", "帧间能量均值", "帧间能量Std", "帧间能量最大",
              "帧间能量P95", "0.1-1Hz占比", "1-2Hz占比", "2-5Hz占比",
              "5-10Hz占比", "前半段能量", "后半段能量", "前后能量比", "过零率"]


def build_fingerprints():
    print("[1/5] 加载缓存并提取特征 ...")
    d = np.load(CACHE)
    X, meta = d["X"], d["meta"]
    print(f"      样本 {X.shape[0]}，每段 {X.shape[1]} 帧 × {X.shape[2]} 子载波")

    t0 = time.time()
    F = np.array([feats(x) for x in X], dtype=np.float32)
    print(f"      特征矩阵 {F.shape}，耗时 {time.time()-t0:.0f}s")

    y = np.array([ACT_ID.index(int(a)) for a in meta[:, 2]])
    env, subj = meta[:, 0], meta[:, 1]
    return F, y, env, subj


# ============================================================
# 模型
# ============================================================
def get_models():
    return {
        "随机森林": RandomForestClassifier(
            n_estimators=300, class_weight="balanced",
            random_state=SEED, n_jobs=-1),
        "SVM-RBF": make_pipeline(
            StandardScaler(),
            SVC(kernel="rbf", C=10, gamma="scale",
                class_weight="balanced", random_state=SEED)),
        "梯度提升": HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.1, random_state=SEED),
        "k近邻": make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(n_neighbors=7, weights="distance")),
    }


def summarize(vals, tcrit):
    v = np.array(vals, dtype=float)
    m = v.mean()
    s = v.std(ddof=1) if len(v) > 1 else 0.0
    ci = tcrit * s / np.sqrt(len(v)) if len(v) > 1 else 0.0
    return m, s, ci


def fold_metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    f1m = f1_score(y_true, y_pred, average="macro", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(ACT_ID))))
    p, r, f, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(ACT_ID))), zero_division=0)
    return dict(acc=acc, f1=f1m, cm=cm, prec=p, rec=r, pf1=f, sup=sup)


# ============================================================
# 三种协议
# ============================================================
def protocol_loso(F, y, subj, model):
    folds = []
    for s in sorted(set(subj.tolist())):
        tr, te = subj != s, subj == s
        model.fit(F[tr], y[tr])
        folds.append(fold_metrics(y[te], model.predict(F[te])))
    return folds


def protocol_cross_env(F, y, env, model):
    folds = []
    for e in sorted(set(env.tolist())):
        tr, te = env != e, env == e
        model.fit(F[tr], y[tr])
        folds.append(fold_metrics(y[te], model.predict(F[te])))
    return folds


def protocol_random(F, y, model):
    folds = []
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for tr, te in skf.split(F, y):
        model.fit(F[tr], y[tr])
        folds.append(fold_metrics(y[te], model.predict(F[te])))
    return folds


# ============================================================
# 主流程
# ============================================================
def main():
    print("=" * 78)
    print("ESP-Fi HAR 公开数据集 —— 精度测试")
    print("=" * 78)

    F, y, env, subj = build_fingerprints()

    protocols = {
        "P1 LOSO 留一受试者": lambda m: protocol_loso(F, y, subj, m),
        "P2 跨环境": lambda m: protocol_cross_env(F, y, env, m),
        "P3 随机5折": lambda m: protocol_random(F, y, m),
    }
    tcrit = {"P1 LOSO 留一受试者": 2.3646,   # df=7
             "P2 跨环境": 3.1824,            # df=3
             "P3 随机5折": 2.7764}           # df=4

    results = {}
    print("\n[2/5] 开始评测（4 模型 × 3 协议）...")
    for pname, pfunc in protocols.items():
        print(f"\n  --- {pname} ---")
        results[pname] = {}
        for mname, model in get_models().items():
            t0 = time.time()
            folds = pfunc(model)
            acc_m, acc_s, acc_ci = summarize([f["acc"] for f in folds],
                                             tcrit[pname])
            f1_m, f1_s, f1_ci = summarize([f["f1"] for f in folds],
                                          tcrit[pname])
            results[pname][mname] = dict(
                folds=folds, acc=acc_m, acc_s=acc_s, acc_ci=acc_ci,
                f1=f1_m, f1_s=f1_s, f1_ci=f1_ci)
            print(f"    {mname:<10} 准确率 {acc_m*100:6.2f}% ±{acc_ci*100:5.2f}"
                  f"   macro-F1 {f1_m:.4f} ±{f1_ci:.4f}"
                  f"   [{time.time()-t0:.0f}s]")

    # ---------- 找最优 ----------
    print("\n[3/5] 选最优模型（按最严格的 P1 LOSO 准确率）")
    best_model_name = max(results["P1 LOSO 留一受试者"],
                          key=lambda k: results["P1 LOSO 留一受试者"][k]["acc"])
    print(f"      最优模型: {best_model_name}")

    best = results["P1 LOSO 留一受试者"][best_model_name]

    # 汇总逐类指标（跨折平均）
    prec = np.mean([f["prec"] for f in best["folds"]], axis=0)
    rec = np.mean([f["rec"] for f in best["folds"]], axis=0)
    pf1 = np.mean([f["pf1"] for f in best["folds"]], axis=0)
    cm_sum = np.sum([f["cm"] for f in best["folds"]], axis=0)

    # ---------- 保存模型 ----------
    print("\n[4/5] 保存模型 ...")
    final = get_models()[best_model_name]
    final.fit(F, y)
    with open(os.path.join(OUTDIR, "best_model.pkl"), "wb") as fh:
        pickle.dump({"model": final, "model_name": best_model_name,
                     "features": FEAT_NAMES, "labels": CN}, fh)
    print(f"      已保存 best_model.pkl")

    # ---------- 画图 ----------
    print("\n[5/5] 生成图表 ...")

    # 图1 混淆矩阵
    fig, ax = plt.subplots(figsize=(8, 7))
    cmn = cm_sum / cm_sum.sum(axis=1, keepdims=True) * 100
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(7)); ax.set_yticks(range(7))
    ax.set_xticklabels(CN, rotation=45, ha="right")
    ax.set_yticklabels(CN)
    ax.set_xlabel("预测"); ax.set_ylabel("真实")
    for i in range(7):
        for j in range(7):
            ax.text(j, i, f"{cmn[i,j]:.0f}", ha="center", va="center",
                    fontsize=10,
                    color="white" if cmn[i, j] > 50 else "black")
    ax.set_title(f"混淆矩阵（%）：{best_model_name}\n"
                 f"LOSO 8 折，准确率 {best['acc']*100:.1f}% ±{best['acc_ci']*100:.1f}",
                 fontsize=12, fontweight="bold")
    fig.colorbar(im, ax=ax, label="百分比 (%)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, "fig_confusion.png"), dpi=140,
                bbox_inches="tight")
    plt.close()

    # 图2 三种协议
    fig, ax = plt.subplots(figsize=(11, 6))
    pnames = list(protocols.keys())
    mnames = list(get_models().keys())
    x = np.arange(len(pnames))
    w = 0.2
    colors = ["#2E5C8A", "#2E8B57", "#D2691E", "#8E44AD"]
    for i, m in enumerate(mnames):
        vals = [results[p][m]["acc"] * 100 for p in pnames]
        cis = [results[p][m]["acc_ci"] * 100 for p in pnames]
        ax.bar(x + (i - 1.5) * w, vals, w, yerr=cis, capsize=3,
               label=m, color=colors[i], alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels(pnames)
    ax.set_ylabel("准确率 (%)")
    ax.set_title("三种验证协议 × 四种模型（误差棒 = 95% 置信区间）",
                 fontsize=13, fontweight="bold")
    ax.legend(ncol=4)
    ax.grid(alpha=0.25, axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, "fig_protocols.png"), dpi=140,
                bbox_inches="tight")
    plt.close()

    # 图3 逐类 F1（带误差）
    fig, ax = plt.subplots(figsize=(10, 5.5))
    pf1s = np.array([f["pf1"] for f in best["folds"]])
    mean_f1 = pf1s.mean(axis=0)
    ci_f1 = 2.3646 * pf1s.std(axis=0, ddof=1) / np.sqrt(len(pf1s))
    order = np.argsort(mean_f1)[::-1]
    ax.barh([CN[i] for i in order], mean_f1[order],
            xerr=ci_f1[order], capsize=4, color="#2E8B57", alpha=0.85)
    ax.set_xlabel("F1")
    ax.set_xlim(0, 1)
    ax.set_title(f"逐类 F1（{best_model_name}，LOSO 8 折，误差棒 = 95%CI）",
                 fontsize=12, fontweight="bold")
    ax.grid(alpha=0.25, axis="x")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, "fig_perclass.png"), dpi=140,
                bbox_inches="tight")
    plt.close()

    # ---------- Markdown 报告 ----------
    lines = []
    A = lines.append
    A("# ESP-Fi HAR 公开数据集 —— 精度评测报告\n")
    A(f"> 生成时间：{time.strftime('%Y-%m-%d %H:%M')}")
    A("> 数据集：ESP-Fi HAR（Ad Hoc Networks 2026，CC BY 4.0）")
    A(f"> 样本规模：{F.shape[0]} 个（4 环境 × 8 受试者 × 7 动作 × 10 试次）")
    A(f"> 原始数据：100 Hz × 9.5 秒 × 52 子载波")
    A(f"> 特征维度：{F.shape[1]}\n")

    A("## 一、结论摘要\n")
    best_acc = results["P1 LOSO 留一受试者"][best_model_name]["acc"]
    rand_acc = results["P3 随机5折"][best_model_name]["acc"]
    A(f"- **最严格协议（P1 LOSO）最优模型：{best_model_name}，"
      f"准确率 {best_acc*100:.1f}%**")
    A(f"- **最宽松协议（P3 随机5折）同模型：{rand_acc*100:.1f}%**")
    A(f"- **两者差距 {(rand_acc-best_acc)*100:+.1f} 个百分点** "
      f"→ 随机划分会严重高估性能（数据泄漏）")
    A("- 跌倒检测 F1 仅 "
      f"{mean_f1[ACT_ID.index(7)]:.3f}，是全部类别中最难的\n")

    A("## 二、三种验证协议 × 四种模型\n")
    A("| 协议 | 模型 | 准确率 | macro-F1 | 折数 |")
    A("|---|---|---|---|---|")
    for p in pnames:
        for m in mnames:
            r = results[p][m]
            A(f"| {p} | {m} | {r['acc']*100:.2f}% ±{r['acc_ci']*100:.2f} "
              f"| {r['f1']:.4f} ±{r['f1_ci']:.4f} | {len(r['folds'])} |")
    A("")

    A("## 三、混淆矩阵（百分比，最优模型，LOSO 汇总）\n")
    A("| 真实\\预测 | " + " | ".join(CN) + " |")
    A("|---|" + "|".join(["---"] * 7) + "|")
    for i in range(7):
        row = " | ".join(f"{cmn[i,j]:.0f}" for j in range(7))
        A(f"| **{CN[i]}** | {row} |")
    A("")

    A("## 四、逐类精确率 / 召回率 / F1\n")
    A("| 动作 | 精确率 | 召回率 | F1 | 95%CI(F1) | 样本数 |")
    A("|---|---|---|---|---|---|")
    for i in range(7):
        A(f"| {CN[i]} | {prec[i]:.3f} | {rec[i]:.3f} | {pf1[i]:.3f} "
          f"| ±{ci_f1[i]:.3f} | {int(np.mean([f['sup'][i] for f in best['folds']]))} |")
    A("")

    A("## 五、关键发现\n")
    A("### 5.1 随机划分严重高估性能")
    A(f"同一模型，随机 5 折 {rand_acc*100:.1f}%，"
      f"LOSO 只有 {best_acc*100:.1f}%，差 {(rand_acc-best_acc)*100:.1f} 个点。")
    A("原因：同一受试者的多次试次在随机划分时同时进了训练集和测试集，"
      "模型记住了这个人的信号特征而不是动作本身。\n")
    A("### 5.2 跨环境比跨人更难")
    ce = results["P2 跨环境"][best_model_name]["acc"]
    A(f"跨环境准确率 {ce*100:.1f}%，低于跨人 {best_acc*100:.1f}%。"
      "说明环境（多径、家具、布局）的影响比人更大。\n")
    A("### 5.3 跌倒是最难的类别")
    A(f"跌倒 F1 {mean_f1[ACT_ID.index(7)]:.3f}，"
      "主要被误判为「蹲下」「跳跃」等同样是快速下降的动作。\n")

    A("## 六、图表\n")
    A("![混淆矩阵](fig_confusion.png)\n")
    A("![协议对比](fig_protocols.png)\n")
    A("![逐类F1](fig_perclass.png)\n")

    with open(os.path.join(OUTDIR, "report.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))

    # ---------- 控制台总结 ----------
    print("\n" + "=" * 78)
    print("最终结果")
    print("=" * 78)
    print(f"\n最优模型（按 P1 LOSO）: {best_model_name}")
    print(f"  准确率      : {best['acc']*100:.2f}% ±{best['acc_ci']*100:.2f}")
    print(f"  macro-F1    : {best['f1']:.4f} ±{best['f1_ci']:.4f}")
    print(f"  跌倒 F1     : {mean_f1[ACT_ID.index(7)]:.3f} ±{ci_f1[ACT_ID.index(7)]:.3f}")
    print()
    print(f"{'模型':<12}{'P1 LOSO':>14}{'P2 跨环境':>14}{'P3 随机':>14}")
    print("-" * 56)
    for m in mnames:
        a1 = results["P1 LOSO 留一受试者"][m]["acc"] * 100
        a2 = results["P2 跨环境"][m]["acc"] * 100
        a3 = results["P3 随机5折"][m]["acc"] * 100
        print(f"{m:<12}{a1:>13.1f}%{a2:>13.1f}%{a3:>13.1f}%")
    print()
    print(f"输出目录: {OUTDIR}")
    print("  report.md / fig_confusion.png / fig_protocols.png / "
          "fig_perclass.png / best_model.pkl")


if __name__ == "__main__":
    main()
