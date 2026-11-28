# -*- coding: utf-8 -*-
r"""
plot_unified.py —— 由 raw/unified_results.json 生成：
  figures/fig11_unified.png  （LOPO / 域内 / 联合 三联图）
  figures/tab_unified.md     （三组数字 + 归一化消融 + 口径说明）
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
RES = os.path.join(HERE, "raw", "unified_results.json")


def main():
    d = json.load(open(RES, encoding="utf-8"))
    lopo = d["A_lopo"]
    ind = d["B_in_domain"]
    joint = d.get("C_joint", {})
    cmp = d.get("comparison", {})
    abl = d.get("norm_ablation", {})

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0))
    # (a) LOPO：旧 vs 新
    ax = axes[0]
    names = [f["fold"] for f in lopo]
    new = [f["acc_mean"] * 100 for f in lopo]
    err = [f["acc_std"] * 100 for f in lopo]
    old = [2.0, 17.2, 37.3]                    # 上一版 9 类 LOPO（同折）
    x = np.arange(len(names))
    ax.bar(x - 0.19, old, 0.36, label="Prev 9-class", color="#9aa5b1",
           edgecolor="black", linewidth=.5)
    ax.bar(x + 0.19, new, 0.36, yerr=err, capsize=3, label="Unified 5-class",
           color="#2f6db3", edgecolor="black", linewidth=.5)
    for i, v in enumerate(new):
        ax.text(i + 0.19, v + err[i] + 1.5, f"{v:.1f}", ha="center", fontsize=8)
    for i, v in enumerate(old):
        ax.text(i - 0.19, v + 1.5, f"{v:.1f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([n.replace("→", "\n→") for n in names],
                                         fontsize=8)
    ax.set_ylabel("Accuracy (%)"); ax.set_ylim(0, 100)
    ax.set_title(f"(a) LOPO: new mean {np.mean(new):.1f}% "
                 f"(prev {cmp.get('old_9class_lopo_mean', 18.9)}%)", fontsize=9)
    ax.legend(fontsize=7, loc="upper left"); ax.grid(axis="y", alpha=.25)

    # (b) 域内
    ax = axes[1]
    pos = [b["position"] for b in ind]
    acc = [b["acc_mean"] * 100 for b in ind]
    aerr = [b["acc_std"] * 100 for b in ind]
    ax.bar(pos, acc, 0.55, yerr=aerr, capsize=3, color="#2fbf71",
           edgecolor="black", linewidth=.5)
    for i, v in enumerate(acc):
        ax.text(i, v + aerr[i] + 1.2, f"{v:.1f}", ha="center", fontsize=8)
    ax.set_ylim(0, 100); ax.set_ylabel("Accuracy (%)")
    ax.set_title("(b) In-domain 5-fold (per position)", fontsize=9)
    ax.grid(axis="y", alpha=.25)

    # (c) 联合 P03 + 旧零样本
    ax = axes[2]
    vals = [3.0, joint.get("acc_mean", 0) * 100]
    labels = ["Old model\nzero-shot", "Unified\njoint (P03 5-fold)"]
    colors = ["#c0392b", "#2f6db3"]
    ax.bar(labels, vals, 0.55, color=colors, edgecolor="black", linewidth=.5)
    for i, v in enumerate(vals):
        ax.text(i, v + 1.2, f"{v:.1f}", ha="center", fontsize=8)
    ax.set_ylim(0, 100); ax.set_ylabel("Accuracy (%)")
    ax.set_title("(c) Joint training on P03", fontsize=9)
    ax.grid(axis="y", alpha=.25)

    fig.suptitle("Unified 5-class model: LOPO / in-domain / joint  "
                 f"(norm={d['protocol']['norm']}, 3 seeds)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig11_unified.png"), dpi=200)
    plt.close(fig)

    # ---- 表格 ----
    lines = [
        "# 统一 5 类模型结果 / Unified 5-class results",
        "",
        "> **三组数字严格分开，不得混说。** "
        f"任务：{', '.join(d['protocol']['classes'])}；骨干 seednet_final（冻结 stem/layer1，"
        "微调 layer2/layer3 + 头）；损失 CE + 0.3·CE(aux) + 0.1·SupCon；3 seeds（0/17/42）；"
        "按段分组。",
        "",
        "## A. LOPO（目标位置无标注）",
        "",
        "| Fold | Prev 9-class | **Unified 5-class** | macro-F1 | n |",
        "|---|---|---|---|---|",
    ]
    old_map = {"P1+P2→P03": 2.0, "P1+P03→P2": 17.2, "P2+P03→P1": 37.3}
    for f in lopo:
        lines.append(f"| {f['fold']} | {old_map.get(f['fold'], '—')}% | "
                     f"**{f['acc_mean']*100:.1f}% ± {f['acc_std']*100:.1f}** | "
                     f"{f['macro_f1_mean']:.3f} | {f['n']} |")
    lines.append(f"| **均值** | {cmp.get('old_9class_lopo_mean', 18.9)}% | "
                 f"**{cmp.get('new_5class_lopo_mean', 0):.1f}%** | — | — |")
    lines += [
        "",
        "## B. 域内（各位置内部按段 5 折）",
        "",
        "| Position | Accuracy | macro-F1 | folds | n |",
        "|---|---|---|---|---|",
    ]
    for b in ind:
        lines.append(f"| {b['position']} | **{b['acc_mean']*100:.1f}% ± "
                     f"{b['acc_std']*100:.1f}** | {b['macro_f1_mean']:.3f} | "
                     f"{', '.join(f'{a*100:.1f}' for a in b['fold_acc'])} | {b['n']} |")
    lines += [
        "",
        "## C. 联合训练（全量 P1+P2+P03）→ P03 段分组 5 折",
        "",
        f"- P03：**{joint.get('acc_mean', 0)*100:.1f}% ± {joint.get('acc_std', 0)*100:.1f}**"
        f"（folds {', '.join(f'{a*100:.1f}' for a in joint.get('fold_acc', []))}）；"
        f"最终全量模型 P03 holdout = {d.get('final_model', {}).get('p03_holdout_acc', 0)*100:.1f}%",
        "",
        "## 归一化消融（关键：Lead 假设的检验）",
        "",
        "| Norm | LOPO 三折 | 均值 |",
        "|---|---|---|",
    ]
    for k in ("ratio_csibench", "csibench", "ratio_only"):
        v = abl.get(k, {})
        if v:
            lines.append(f"| {k} | {', '.join(f'{a:.1f}' for a in v.get('folds', []))} | "
                         f"{v.get('lopo_mean', 0):.1f}% |")
    lines += [
        "",
        f"**结论**：{abl.get('conclusion', '')}",
        "",
        "## 口径与红线",
        "",
        "- LOPO 是“目标位置完全无标注”，**不得写成“跨位置可用”**；"
        "联合训练/域内数字也不得冒充跨位置。",
        "- 公开数据（3DO/ESP-Fi）仅作辅助正则（权重 0.3），**未计入以上任何指标**。",
        "- 类别覆盖：`sit` 仅在 P03、`fall` 仅在 P1/P2；P03 的 `run` 仅 2 段、`stand` 仅 4 段"
        "（已并入 sit）→ 相关结论标注**样本不足**。",
        f"- 泄漏断言：{len(d.get('leak_checks', []))} 条，全部通过="
        f"{d.get('all_assertions_passed')}（同段窗口不跨折；LOPO 测试位置不在训练集中）。",
        "- 新旧口径差异：旧=9 类、P03 原始 200Hz 窗；新=5 类、P03 经 2× 块平均到 100Hz 对齐，"
        "因此增益不能全部归因于模型结构（归一化本身无贡献，见上表）。",
        "",
        "*数据：`raw/unified_results.json`；脚本：`csi_firmware/tools/train_unified.py`、"
        "`plot_unified.py`；ONNX：`raw/unified_model.onnx`。*",
    ]
    with open(os.path.join(FIG, "tab_unified.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote fig11_unified.png + tab_unified.md")
    print("LOPO:", [round(f["acc_mean"] * 100, 1) for f in lopo],
          "mean", cmp.get("new_5class_lopo_mean"))


if __name__ == "__main__":
    raise SystemExit(main())
