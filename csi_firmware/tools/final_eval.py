# -*- coding: utf-8 -*-
r"""
守望-Net PRO 最终评估 —— 与所有历史结果横向对比

用法:
    python final_eval.py                          # 用默认模型
    python final_eval.py --model raw/pro_v1.pth
"""
import sys
import os
import argparse

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             f1_score, confusion_matrix)

from unified_dataset import (load_all, UNIFIED_CN, N_CLASS, WIN, N_SUB)
from train_pro import AugDataset
from shouwangnet_v3 import ShouWangNetV3

DOM_NAMES = ["我们P1", "我们P2", "3DO-d1", "3DO-d2", "3DO-d3",
             "ESP-e1", "ESP-e2", "ESP-e3", "ESP-e4"]


def eval_idx(net, X, y, d, idx, dev, bs=64):
    net.eval()
    ds = AugDataset(X[idx], y[idx], d[idx], train=False)
    dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0)
    yt, yp = [], []
    with torch.no_grad():
        for x, a, _ in dl:
            yp.append(net(x.to(dev))["act"].argmax(1).cpu().numpy())
            yt.append(a.numpy())
    return np.concatenate(yt), np.concatenate(yp)


def row(tag, yt, yp):
    present = sorted(set(yt.tolist()))
    a = accuracy_score(yt, yp)
    b = balanced_accuracy_score(yt, yp)
    f = f1_score(yt, yp, average="macro", labels=present, zero_division=0)
    print(f"  {tag:<26} {a*100:>7.1f}%{b*100:>9.1f}%{f:>10.3f}{len(yt):>8}")
    return a, b, f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="raw/pro_v1.pth")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    dev = args.device
    torch.set_num_threads(14)

    print("=" * 82)
    print("守望-Net PRO 最终评估")
    print("=" * 82)

    X, y, d = load_all(verbose=False)
    print(f"数据 {X.shape}  类别 {N_CLASS}  域 {len(set(d.tolist()))}")

    # 建模型
    net = ShouWangNetV3(n_sub=N_SUB, window=WIN, n_class=N_CLASS,
                        n_domain=9, use_domain_head=True).to(dev)

    if os.path.exists(args.model):
        ck = torch.load(args.model, map_location=dev, weights_only=False)
        net.load_state_dict(ck["state"])
        print(f"✅ 已加载模型 {args.model}")
        if "res" in ck:
            print(f"   训练时的最终评估: {ck['res']}")
    else:
        print(f"⚠️ 模型 {args.model} 不存在，用随机权重演示")
    net.eval()

    print("\n" + "=" * 82)
    print("分域评估")
    print("=" * 82)
    print(f"  {'域':<26}{'准确率':>8}{'平衡率':>10}{'macroF1':>11}{'样本':>8}")
    print("  " + "-" * 63)

    results = {}
    for di, dn in enumerate(DOM_NAMES):
        idx = np.where(d == di)[0]
        if len(idx) == 0:
            continue
        yt, yp = eval_idx(net, X, y, d, idx, dev)
        results[dn] = (row(dn, yt, yp), idx)

    # ---- 核心：我们 P2 ----
    i_p2 = np.where(d == 1)[0]
    if len(i_p2):
        yt, yp = eval_idx(net, X, y, d, i_p2, dev)
        print("\n" + "=" * 82)
        print("⭐ 我们 P2（跨位置）每类表现")
        print("=" * 82)
        print(f"  {'类别':<6}{'实际段数':>10}{'认对':>8}{'F1':>8}")
        print("  " + "-" * 34)
        f1 = f1_score(yt, yp, average=None, labels=range(N_CLASS),
                      zero_division=0)
        for i in sorted(set(yt.tolist())):
            n = int((yt == i).sum())
            c = int(((yt == i) & (yp == i)).sum())
            print(f"  {UNIFIED_CN[i]:<6}{n:>10}{c:>8}{f1[i]:>8.2f}")

        print("\n  混淆矩阵（行=真实，列=预测）")
        present = sorted(set(yt.tolist()))
        cm = confusion_matrix(yt, yp, labels=present)
        print("        " + "".join(f"{UNIFIED_CN[i][:2]:>5}" for i in present))
        for a_, i in enumerate(present):
            print(f"  {UNIFIED_CN[i]:<6}" +
                  "".join(f"{cm[a_][b_]:>5}" for b_ in range(len(present))))

    # ---- 横向对比 ----
    print("\n" + "=" * 82)
    print("横向对比：所有历史结果")
    print("=" * 82)
    print(f"  {'方法':<34}{'同位置':>12}{'跨位置':>12}{'类别数':>9}")
    print("  " + "-" * 68)
    p1 = results.get("我们P1", ((0,),))[0][0] if "我们P1" in results else 0
    p2 = results.get("我们P2", ((0,),))[0][0] if "我们P2" in results else 0
    print(f"  {'手工特征 26维 + 随机森林':<34}{'75.2%':>12}{'15.2%':>12}{'8':>9}")
    print(f"  {'守望-Net v3 (50Hz,100帧)':<34}{'—':>12}{'15.5%':>12}{'8':>9}")
    print(f"  {'守望-Net PRO (100Hz,200帧)':<34}"
          f"{p1*100:>11.1f}%{p2*100:>11.1f}%{N_CLASS:>9}")

    print("\n" + "=" * 82)
    print("公开基准参考（引用值，未在本机复现；CSI-Bench 官方为 7 个任务）")
    print("=" * 82)
    print(f"  {'项目':<26}{'同域':>12}{'跨域':>12}{'类别':>8}")
    print("  " + "-" * 60)
    print(f"  {'WiFlexFormer / 3DO':<26}{'98.4%':>12}{'87.0%':>12}{'3':>8}")
    print(f"  {'CSI-Bench (quoted, 7 tasks)':<26}{'75.4%':>12}{'OOD':>12}{'7':>8}")
    print(f"  {'ESP-Fi HAR':<26}{'69.3%':>12}{'45.5%':>12}{'7':>8}")
    print(f"  {'我们 守望-Net PRO':<26}{f'{p1*100:.1f}%':>12}"
          f"{f'{p2*100:.1f}%':>12}{N_CLASS:>8}")

    # 提升幅度
    print("\n" + "=" * 82)
    print("关键结论")
    print("=" * 82)
    print(f"  相对手工特征基线：")
    print(f"    跨位置 15.2% → {p2*100:.1f}%   "
          f"({'+' if p2*100>=15.2 else ''}{(p2*100-15.2):.1f} 点)")
    print(f"  相对 v3（50Hz）：")
    print(f"    跨位置 15.5% → {p2*100:.1f}%   "
          f"({'+' if p2*100>=15.5 else ''}{(p2*100-15.5):.1f} 点)")
    print(f"  类别数：8 → {N_CLASS}（多了「坐着」）")
    print("=" * 82)


if __name__ == "__main__":
    main()
