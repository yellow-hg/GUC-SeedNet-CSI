# -*- coding: utf-8 -*-
"""生成论文用图（英文标签，300 dpi）。数据缺失时跳过对应图。"""
import json
import os
import glob

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = r"F:\newwork"
OUT = os.path.join(ROOT, "论文-2026", "figures_unified")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight"})

C_MAJ = "#b0b0b0"
C_ONE = "#2b6cb0"
C_EXP = "#dd6b20"
C_TTA = ["#a0aec0", "#4299e1", "#48bb78", "#ed8936", "#e53e3e"]


def load_json(p):
    if os.path.exists(p):
        return json.load(open(p, encoding="utf-8"))
    return None


def fig_indomain():
    d = load_json(os.path.join(ROOT, "results", "indomain_erm", "test_metrics.json"))
    s = load_json(os.path.join(ROOT, "results", "espfi_ch4_erm", "test_metrics.json"))
    if not d:
        return
    names = ["SW", "ESP-Fi", "LOS/NLOS", "3DO"]
    keys = ["sw", "espfi", "losnlos", "3do"]
    acc = [d["test"][k]["acc"] * 100 for k in keys]
    maj = [22.2, 14.3, 41.7, 28.6]
    spec = [72.6, (s["test"]["espfi"]["acc"] * 100 if s else np.nan), np.nan, np.nan]
    x = np.arange(len(names))
    w = 0.26
    fig, ax = plt.subplots(figsize=(6.2, 3.1))
    ax.bar(x - w, maj, w, label="Majority baseline", color=C_MAJ)
    ax.bar(x, acc, w, label="One model (OmniCSI)", color=C_ONE)
    ax.bar(x + w, spec, w, label="Per-dataset specialist", color=C_EXP)
    for i, v in enumerate(acc):
        ax.text(i, v + 1.5, f"{v:.1f}", ha="center", fontsize=8, color=C_ONE, fontweight="bold")
    ax.set_xticks(x, names)
    ax.set_ylabel("Segment accuracy (%)")
    ax.set_ylim(0, 110)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    fig.savefig(os.path.join(OUT, "fig1_indomain.png"))
    plt.close(fig)


def fig_tta():
    names = ["SW", "ESP-Fi", "LOS/NLOS", "3DO"]
    keys = ["sw", "espfi", "losnlos", "3do"]
    ttas = ["none", "recenter", "proto", "full", "bounded"]
    vals = []
    for k in keys:
        row = []
        for t in ttas:
            d = load_json(os.path.join(ROOT, "results", "eval_final", f"indomain_{k}_{t}.json"))
            if d is None:
                d = load_json(os.path.join(ROOT, "results", "eval_lodo", f"indomain_{k}_{t}.json"))
            if d is None:
                d = load_json(os.path.join(ROOT, "results", "eval_indomain", f"{k}_{t}.json"))
            row.append(d["metrics"]["acc"] * 100 if d else np.nan)
        vals.append(row)
    vals = np.array(vals)
    x = np.arange(len(names))
    w = 0.16
    fig, ax = plt.subplots(figsize=(6.4, 3.1))
    for j, t in enumerate(ttas):
        ax.bar(x + (j - 2) * w, vals[:, j], w, label=t, color=C_TTA[j])
    ax.set_xticks(x, names)
    ax.set_ylabel("Segment accuracy (%)")
    ax.set_ylim(0, 110)
    ax.legend(frameon=False, fontsize=8, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    fig.savefig(os.path.join(OUT, "fig2_tta_indomain.png"))
    plt.close(fig)


def fig_joint_common4():
    names = ["SW", "ESP-Fi", "LOS/NLOS"]
    keys = ["sw", "espfi", "losnlos"]
    ttas = ["none", "proto"]
    vals = np.full((len(keys), len(ttas)), np.nan)
    for i, k in enumerate(keys):
        for j, t in enumerate(ttas):
            d = load_json(os.path.join(ROOT, "results", "eval_final", f"joint_common4_{k}_{t}.json"))
            if d:
                vals[i, j] = d["metrics"]["acc"] * 100
    if np.all(np.isnan(vals)):
        return
    x = np.arange(len(names))
    w = 0.32
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    ax.bar(x - w / 2, vals[:, 0], w, label="source-only", color=C_MAJ)
    ax.bar(x + w / 2, vals[:, 1], w, label="+ proto TTA", color=C_ONE)
    for i in range(len(names)):
        for j in range(2):
            if not np.isnan(vals[i, j]):
                ax.text(x[i] + (j - 0.5) * w, vals[i, j] + 1.5, f"{vals[i, j]:.1f}",
                        ha="center", fontsize=7)
    ax.set_xticks(x, names)
    ax.set_ylabel("Common-4 accuracy (%)")
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(os.path.join(OUT, "fig3_joint_common4.png"))
    plt.close(fig)


def fig_fewshot():
    targets = ["sw", "espfi", "losnlos"]
    labels = ["→ SW", "→ ESP-Fi", "→ LOS/NLOS"]
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    colors = ["#2b6cb0", "#dd6b20", "#38a169"]
    for t, lab, c in zip(targets, labels, colors):
        d = load_json(os.path.join(ROOT, "results", "eval_final", f"lodo_common4_{t}_fewshot.json"))
        if not d:
            continue
        ks = [int(k) for k in d["results"]]
        acc = [d["results"][str(k)]["acc_mean"] * 100 for k in ks]
        ax.plot(ks, acc, marker="o", ms=4, label=lab, color=c)
    ax.set_xlabel("Labeled segments per class (K)")
    ax.set_ylabel("Common-4 accuracy (%)")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(os.path.join(OUT, "fig4_fewshot.png"))
    plt.close(fig)


def fig_threshold():
    # joint SW / ESP-Fi: fixed tau risk-coverage curve; LODO as dashed
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    for key, lab, color in [("joint_common4_sw_none", "joint SW", "#2b6cb0"),
                            ("joint_common4_espfi_none", "joint ESP-Fi", "#dd6b20"),
                            ("lodo_common4_espfi_none", "LODO ESP-Fi", "#e53e3e")]:
        d = load_json(os.path.join(ROOT, "results", "eval_final", key + ".json"))
        if not d:
            continue
        fixed = d["threshold"]["fixed"]
        taus = sorted(fixed, key=float)
        cov = [fixed[t]["coverage"] * 100 for t in taus]
        risk = [fixed[t]["selective_risk"] * 100 for t in taus]
        ax.plot(cov, risk, marker="o", ms=3, label=lab, color=color)
        cs = d["threshold"]["conformal_sup"]
        if cs and cs["coverage"] is not None:
            ax.scatter([cs["coverage"] * 100], [(1 - cs["selective_acc"]) * 100],
                       marker="*", s=80, color=color, zorder=5)
    ax.set_xlabel("Coverage (%)")
    ax.set_ylabel("Selective risk (%)")
    ax.set_xlim(0, 105)
    ax.set_ylim(0, 70)
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(os.path.join(OUT, "fig5_threshold.png"))
    plt.close(fig)


def fig_drift():
    d = load_json(os.path.join(ROOT, "results", "drift_sweep_joint_common4.json"))
    if not d:
        return
    kinds = sorted(set(r["kind"] for r in d))
    fig, axes = plt.subplots(1, len(kinds), figsize=(3.0 * len(kinds), 2.6), squeeze=False)
    for ax, kind in zip(axes[0], kinds):
        for tta, color in (("none", "#a0aec0"), ("proto", "#48bb78"), ("bounded", "#e53e3e")):
            rows = [r for r in d if r["kind"] == kind and r["tta"] == tta]
            rows.sort(key=lambda r: r["level"])
            ax.plot([r["level"] for r in rows], [r["acc"] * 100 for r in rows],
                    marker="o", ms=3, label=tta, color=color)
        ax.set_title(kind)
        ax.set_xlabel("Drift level")
        ax.set_ylabel("Accuracy (%)")
        ax.set_ylim(0, 100)
    axes[0][0].legend(frameon=False, fontsize=7)
    fig.savefig(os.path.join(OUT, "fig4_drift_envelope.png"))
    plt.close(fig)


def fig_architecture():
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    ax.axis("off")
    boxes = [
        (0.02, 0.55, 0.16, 0.30, "CSI amplitude\n[B,200,64]"),
        (0.21, 0.55, 0.18, 0.30, "4-channel\nnormalization"),
        (0.42, 0.55, 0.18, 0.30, "Shared encoder\nCNN + FFT"),
        (0.63, 0.70, 0.16, 0.22, "10-class\nontology head"),
        (0.63, 0.38, 0.16, 0.22, "128-D\nembedding"),
        (0.82, 0.70, 0.16, 0.22, "Label-space\nmasking"),
        (0.82, 0.38, 0.16, 0.22, "Bounded TTA\n+ conformal"),
    ]
    for x, y, w, h, t in boxes:
        ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, lw=1.2, ec="#2d3748"))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=7.5)
    arrows = [((0.18, 0.70), (0.21, 0.70)), ((0.39, 0.70), (0.42, 0.70)),
              ((0.60, 0.70), (0.63, 0.81)), ((0.60, 0.70), (0.63, 0.49)),
              ((0.79, 0.81), (0.82, 0.81)), ((0.79, 0.49), (0.82, 0.49))]
    for (x1, y1), (x2, y2) in arrows:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", lw=1.0, color="#2d3748"))
    fig.savefig(os.path.join(OUT, "fig0_architecture.png"))
    plt.close(fig)


if __name__ == "__main__":
    fig_architecture()
    fig_indomain()
    fig_tta()
    fig_joint_common4()
    fig_fewshot()
    fig_threshold()
    fig_drift()
    print("figures ->", OUT)
