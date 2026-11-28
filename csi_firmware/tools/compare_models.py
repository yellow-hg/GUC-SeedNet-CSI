# -*- coding: utf-8 -*-
r"""
三版模型横向对比 + 最优选择

对比:
  v1  : 单阶段全数据（PRO）
  v2  : 两阶段无回放（会灾难性遗忘）
  v2b : 两阶段 + 30% 回放（防遗忘）

输出:
  · 每版在 P1 / P2 / 3DO-d3 的准确率
  · 拒识曲线（覆盖率 vs 覆盖内准确率）
  · 综合推荐

用法: python compare_models.py
"""
import sys
import os

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from unified_dataset import load_all, UNIFIED_CN, N_CLASS, WIN, N_SUB
from train_pro2 import AugDS
from shouwangnet_v3 import ShouWangNetV3

MODELS = [
    ("v1  单阶段", "raw/pro_v1.pth"),
    ("v2  两阶段无回放", "raw/pro_v2.pth"),
    ("v2b 两阶段+回放", "raw/pro_v2b.pth"),
]


def load_net(path, dev):
    ck = torch.load(path, map_location=dev, weights_only=False)
    net = ShouWangNetV3(n_sub=N_SUB, window=WIN, n_class=N_CLASS,
                        n_domain=9, use_domain_head=True).to(dev)
    net.load_state_dict(ck["state"])
    net.eval()
    T = float(ck.get("temperature", 1.0))
    return net, T


def eval_idx(net, X, y, d, idx, dev, T=1.0, bs=64):
    ds = AugDS(X[idx], y[idx], d[idx], augment=False)
    dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0)
    yt, pr = [], []
    with torch.no_grad():
        for x, a, _ in dl:
            lo = net(x.to(dev))["act"] / T
            pr.append(torch.softmax(lo, 1).cpu().numpy())
            yt.append(a.numpy())
    return np.concatenate(yt), np.concatenate(pr)


def cov_acc(yt, prob, thr):
    yp = prob.argmax(1)
    conf = prob.max(1)
    keep = conf >= thr
    if keep.sum() == 0:
        return 0.0, 0.0
    return keep.mean(), accuracy_score(yt[keep], yp[keep])


def main():
    dev = "cpu"
    torch.set_num_threads(14)

    print("=" * 86)
    print("守望-Net 三版模型横向对比")
    print("=" * 86)

    X, y, d = load_all(verbose=False)
    i_p1 = np.where(d == 0)[0]
    i_p2 = np.where(d == 1)[0]
    i_d3 = np.where(d == 4)[0]
    print(f"数据 {X.shape}")
    print(f"P1 {len(i_p1)} / P2 {len(i_p2)} / 3DO-d3 {len(i_d3)}\n")

    print(f"  {'模型':<18}{'P1':>10}{'P2':>10}{'3DO-d3':>10}"
          f"{'平均':>10}{'T':>8}")
    print("  " + "-" * 66)

    all_res = {}
    for name, path in MODELS:
        if not os.path.exists(path):
            print(f"  {name:<18}{'模型不存在':>10}")
            continue
        net, T = load_net(path, dev)
        accs = []
        line = f"  {name:<18}"
        for idx in (i_p1, i_p2, i_d3):
            yt, prob = eval_idx(net, X, y, d, idx, dev, T)
            a = accuracy_score(yt, prob.argmax(1))
            accs.append(a)
            line += f"{a*100:>9.1f}%"
        line += f"{np.mean(accs)*100:>9.1f}%{T:>7.2f}"
        print(line)
        all_res[name] = (accs, net, T)

    # ---------------- 拒识曲线 ----------------
    print("\n" + "=" * 86)
    print("拒识曲线（覆盖率 / 覆盖内准确率）")
    print("=" * 86)
    thresholds = [0.0, 0.4, 0.5, 0.6, 0.7, 0.8]
    for name, (accs, net, T) in all_res.items():
        print(f"\n  【{name}】")
        print(f"    {'阈值':>6}{'P1覆盖':>10}{'P1覆盖内':>11}"
              f"{'P2覆盖':>10}{'P2覆盖内':>11}")
        print("    " + "-" * 48)
        for thr in thresholds:
            yt1, p1 = eval_idx(net, X, y, d, i_p1, dev, T)
            yt2, p2 = eval_idx(net, X, y, d, i_p2, dev, T)
            c1, a1 = cov_acc(yt1, p1, thr)
            c2, a2 = cov_acc(yt2, p2, thr)
            print(f"    {thr:>6.1f}{c1*100:>9.1f}%{a1*100:>10.1f}%"
                  f"{c2*100:>9.1f}%{a2*100:>10.1f}%")

    # ---------------- 最优推荐 ----------------
    print("\n" + "=" * 86)
    print("综合推荐")
    print("=" * 86)
    if not all_res:
        print("  无可用模型")
        return
    best = max(all_res.items(), key=lambda kv: np.mean(kv[1][0]))
    print(f"  按「P1/P2/3DO 平均准确率」最好的是: {best[0]}")
    print(f"    平均 {np.mean(best[1][0])*100:.1f}%")
    print(f"    P1 {best[1][0][0]*100:.1f}%  "
          f"P2 {best[1][0][1]*100:.1f}%  "
          f"3DO-d3 {best[1][0][2]*100:.1f}%")

    print("\n  场景化建议：")
    for name, (accs, net, T) in all_res.items():
        p1, p2, d3 = accs
        good = []
        if p1 >= 0.78:
            good.append("同位置部署")
        if p2 >= 0.28:
            good.append("跨位置泛化")
        if d3 >= 0.85:
            good.append("跨环境鲁棒")
        print(f"    {name:<18} → {' / '.join(good) if good else '较弱'}")

    # ---------------- 三版对比表 ----------------
    print("\n" + "=" * 86)
    print("最终对比表")
    print("=" * 86)
    print(f"  {'版本':<18}{'P1同位置':>12}{'P2跨位置':>12}{'3DO跨天':>12}{'拒识@0.7 P1':>14}")
    print("  " + "-" * 70)
    for name, (accs, net, T) in all_res.items():
        yt1, p1 = eval_idx(net, X, y, d, i_p1, dev, T)
        c1, a1 = cov_acc(yt1, p1, 0.7)
        print(f"  {name:<18}{accs[0]*100:>11.1f}%{accs[1]*100:>11.1f}%"
              f"{accs[2]*100:>11.1f}%{a1*100:>13.1f}%")
    print("=" * 86)


if __name__ == "__main__":
    main()
