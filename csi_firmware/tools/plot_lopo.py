# -*- coding: utf-8 -*-
r"""
plot_lopo.py —— 由 raw/multidomain_results.json 生成：
  figures/fig10_lopo.png   （三折 × 三方法 柱状对比）
  figures/tab_lopo.md      （表格：acc / macro-F1 / 共享类 / 备注）

诚实标注：旧模型在 P1/P2 折是 in-sample（训练集含该位置），图中用斜线标注；
只有 P03 折是真正的零样本。head-only 是"仅重训线性头（无目标位置标注）"。
"""
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
FIG = os.path.join(ROOT, "figures")
RES = os.path.join(HERE, "raw", "multidomain_results.json")


def main():
    d = json.load(open(RES, encoding="utf-8"))
    folds = d["folds"]
    names = [f["name"] for f in folds]
    old = [f["methods"]["old_zero_shot"]["acc"] * 100 for f in folds]
    old_ins = [f["methods"]["old_zero_shot"].get("in_sample", False) for f in folds]
    head = [f["methods"]["head_only_refit"]["acc"] * 100 for f in folds]
    multi = [f["methods"]["multihead_common"]["acc_mean"] * 100 for f in folds]
    multi_std = [f["methods"]["multihead_common"]["acc_std"] * 100 for f in folds]
    shared = [f["methods"]["multihead_common"].get("acc_shared_mean") for f in folds]
    shared = [None if s is None else s * 100 for s in shared]

    x = np.arange(len(folds))
    w = 0.26
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    b1 = ax.bar(x - w, old, w, label="Old model (zero-shot / in-sample)",
                color="#9aa5b1", edgecolor="black", linewidth=0.6)
    for i, ins in enumerate(old_ins):
        if ins:
            b1[i].set_hatch("///")
            b1[i].set_facecolor("#d9dee5")
            ax.text(b1[i].get_x() + b1[i].get_width() / 2, 3,
                    "in-sample", ha="center", va="bottom", fontsize=7,
                    rotation=90, color="white", fontweight="bold")
    ax.bar(x, head, w, label="Head-only refit (no target labels)",
           color="#f2b134", edgecolor="black", linewidth=0.6)
    ax.bar(x + w, multi, w, yerr=multi_std, capsize=4,
           label="Multi-head (ours)", color="#2f6db3",
           edgecolor="black", linewidth=0.6)
    for i, (m, s) in enumerate(zip(multi, multi_std)):
        ax.text(i + w, m + s + 1.5, f"{m:.1f}±{s:.1f}", ha="center",
                va="bottom", fontsize=8)
    for i, h in enumerate(head):
        ax.text(i, h + 1.5, f"{h:.1f}", ha="center", va="bottom", fontsize=8)
    for i, o in enumerate(old):
        ax.text(i - w, o + 1.5, f"{o:.1f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels([n.replace(" → ", "\n→ ") for n in names], fontsize=10)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 100)
    ax.axhline(30, color="#c0392b", linestyle="--", linewidth=0.8)
    ax.text(-0.44, 31.2, "30% reference", color="#c0392b",
            fontsize=8, ha="left")
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
    ax.set_title("Leave-one-position-out (LOPO), 3 seeds; error bars = std",
                 fontsize=10)
    ax.grid(axis="y", alpha=0.25, linewidth=0.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig10_lopo.png"), dpi=200)
    plt.close(fig)

    lines = [
        "# LOPO（leave-one-position-out）结果 / Results",
        "",
        "> 三折 × 3 seeds；`Multi-head` 为共享骨干 + 位置条件头（通用头推理）；"
        "`Head-only refit` 只用训练位置数据重训线性头；旧模型在 P1/P2 折为 **in-sample**，"
        "仅 P03 折是零样本。P1/P2 无 sit、P03 无 fall，类别词表不重叠，另列共享类准确率。",
        "",
        "| Fold | Old model | Head-only refit | Multi-head (ours) | Shared-class acc | Notes |",
        "|---|---|---|---|---|---|",
    ]
    for f in folds:
        m = f["methods"]
        note = ("旧模型 in-sample（训练集含该位置），不作零样本引用"
                if m["old_zero_shot"].get("in_sample") else
                "旧模型真零样本（P03 不在训练集）")
        sh = m["multihead_common"].get("acc_shared_mean")
        lines.append(
            f"| {f['name']} | {m['old_zero_shot']['acc'] * 100:.1f}% | "
            f"{m['head_only_refit']['acc'] * 100:.1f}% | "
            f"**{m['multihead_common']['acc_mean'] * 100:.1f}% ± "
            f"{m['multihead_common']['acc_std'] * 100:.1f}** | "
            f"{'—' if sh is None else f'{sh * 100:.1f}%'} | {note} |")
    means = np.mean([f["methods"]["multihead_common"]["acc_mean"] for f in folds]) * 100
    lines += [
        "",
        f"**LOPO 平均（三折均值）：{means:.1f}%**（低于 30% 参考线；"
        "说明位置条件化头在**目标位置无标注**时仍救不回跨位置失效）。",
        "",
        f"- 现场标注后（few-shot，P03 内部 GroupKFold5）："
        f"{d.get('onsite_head_reference', {}).get('acc', 0) * 100:.1f}%"
        "（不是 LOPO，不得与上表混说）。",
        f"- 泄漏断言：{len(d.get('leak_checks', []))} 条，全部通过="
        f"{d.get('all_assertions_passed')}（同段窗口不跨折；测试位置不在训练位置中）。",
        "- 共享类 = 训练词表 ∩ 测试词表；未共享的类（P03 的 sit、P1/P2 的 fall）"
        "模型无法输出，全词表准确率因此有上限。",
        "",
        "*数据：`raw/multidomain_results.json`；脚本：`csi_firmware/tools/train_multidomain.py`、"
        "`plot_lopo.py`。*",
    ]
    with open(os.path.join(FIG, "tab_lopo.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("wrote fig10_lopo.png + tab_lopo.md")
    print(f"LOPO mean = {means:.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
