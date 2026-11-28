# -*- coding: utf-8 -*-
r"""
先验校正（Logit Adjustment）—— 修复模型偏爱大类的问题

原理（Menon et al., ICLR 2021）：
    模型在训练集类别不均衡时，会对大类给出系统性偏高的概率
    校正方法：  校正后logit = 原logit - τ · log(先验概率)
    
    τ=0  → 不校正（原始模型）
    τ=1  → 完全按先验反比校正
    τ=0.5 → 折中（推荐）

效果：
    · 减少"什么都判成跌倒"
    · 提升小类的召回
    · 不重新训练，零成本

用法: python prior_correction.py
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

from unified_dataset import (load_all, csibench_norm, UNIFIED_CN,
                             N_CLASS, WIN, N_SUB)
from cnn_model import CSICNN


def load_any(p, dev="cpu"):
    ck = torch.load(p, map_location=dev, weights_only=False)
    sd = ck["state"]
    ncls = sd["head_act.weight"].shape[0]
    ndom = 9
    for k, v in sd.items():
        if ("domain_head" in k and k.endswith("weight")
                and v.dim() == 2 and v.shape[1] == 64):
            ndom = v.shape[0]
    net = CSICNN(n_sub=N_SUB, window=WIN, n_class=ncls, n_domain=ndom)
    net.load_state_dict(sd)
    net.eval().to(dev)
    return net, float(ck.get("temperature", 0.7))


class DS(torch.utils.data.Dataset):
    def __init__(self, X, y, d):
        self.X, self.y, self.d = X, y, d

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = csibench_norm(self.X[i].astype(np.float32))
        return (torch.from_numpy(x).unsqueeze(0).permute(0, 2, 1),
                int(self.y[i]), int(self.d[i]))


def get_logits(net, T, X, y, d, idx, dev, bs=64):
    ds = DS(X[idx], y[idx], d[idx])
    dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0)
    yt, lo = [], []
    with torch.no_grad():
        for x, a, _ in dl:
            lo.append((net(x.to(dev))["act"] / T).cpu().numpy())
            yt.append(a.numpy())
    return np.concatenate(yt), np.concatenate(lo)


def apply_prior(logits, priors, tau):
    """校正后 logit = logit - τ·log(prior)"""
    adj = np.log(np.clip(priors, 1e-9, 1)) * tau
    return logits - adj[None, :]


def evaluate(yt, logits, tag, prev=None):
    yp = logits.argmax(1)
    present = sorted(set(yt.tolist()))
    a = accuracy_score(yt, yp)
    b = balanced_accuracy_score(yt, yp)
    f = f1_score(yt, yp, average="macro", labels=present, zero_division=0)
    line = f"  {tag:<26}{a*100:>8.1f}%{b*100:>8.1f}%{f:>9.3f}"
    if prev is not None:
        line += f"{'+' if a>=prev[0] else ''}{(a-prev[0])*100:>7.1f}"
    print(line)
    return a, b, f


def main():
    dev = "cpu"
    torch.set_num_threads(14)

    print("=" * 84)
    print("先验校正实验 —— 修复模型偏爱大类")
    print("=" * 84)

    X, y, d = load_all(verbose=False)
    i_p1 = np.where(d == 0)[0]
    i_p2 = np.where(d == 1)[0]
    i_d3 = np.where(d == 4)[0]
    print(f"数据 {X.shape}  共 {N_CLASS} 类\n")

    # 训练集先验（用全量数据估计）
    priors = np.bincount(y, minlength=N_CLASS).astype(np.float64)
    priors = priors / priors.sum()
    print("训练集类别先验：")
    for i in range(N_CLASS):
        print(f"  {UNIFIED_CN[i]:<4} {priors[i]*100:5.1f}%  "
              + "█" * int(priors[i] * 200))

    model_path = "raw/cnn_v3.pth"
    if not os.path.exists(model_path):
        model_path = "raw/cnn_v1.pth"
    net, T = load_any(model_path, dev)
    print(f"\n模型 {model_path}  T={T:.2f}")

    # 预取 logits
    data = {}
    for tag, idx in (("P1", i_p1), ("P2", i_p2), ("3DO-d3", i_d3)):
        yt, lo = get_logits(net, T, X, y, d, idx, dev)
        data[tag] = (yt, lo)
        print(f"  {tag} logits 已算 {lo.shape}")

    # ---------- 扫描 τ ----------
    print()
    print("=" * 84)
    print("扫描 τ（0 = 不校正，1 = 完全校正）")
    print("=" * 84)
    taus = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2]
    best = {}
    for tag in ("P1", "P2", "3DO-d3"):
        yt, lo = data[tag]
        print(f"\n【{tag}】")
        print(f"  {'τ':<8}{'acc':>9}{'平衡':>9}{'macroF1':>10}")
        print("  " + "-" * 38)
        prev = None
        rows = []
        for tau in taus:
            adj = apply_prior(lo, priors, tau)
            a = accuracy_score(yt, adj.argmax(1))
            b = balanced_accuracy_score(yt, adj.argmax(1))
            present = sorted(set(yt.tolist()))
            f = f1_score(yt, adj.argmax(1), average="macro",
                         labels=present, zero_division=0)
            print(f"  {tau:<8.1f}{a*100:>8.1f}%{b*100:>8.1f}%{f:>10.3f}")
            rows.append((tau, a, b, f))
        best[tag] = rows

    # ---------- 综合最优 τ ----------
    print()
    print("=" * 84)
    print("综合最优 τ（三个数据集平均准确率最高）")
    print("=" * 84)
    scores = []
    for i, tau in enumerate(taus):
        avg = np.mean([best[t][i][1] for t in best])
        avg_bal = np.mean([best[t][i][2] for t in best])
        avg_f1 = np.mean([best[t][i][3] for t in best])
        scores.append((tau, avg, avg_bal, avg_f1))
    print(f"  {'τ':<8}{'平均acc':>10}{'平均平衡':>11}{'平均F1':>10}")
    print("  " + "-" * 40)
    for tau, a, b, f in scores:
        mark = ""
        print(f"  {tau:<8.1f}{a*100:>9.1f}%{b*100:>10.1f}%{f:>10.3f}{mark}")

    finest = max(scores, key=lambda r: r[1])
    print(f"\n  ✅ 准确率最高: τ = {finest[0]:.1f}  ({finest[1]*100:.1f}%)")
    finest_bal = max(scores, key=lambda r: r[2])
    print(f"  ✅ 平衡率最高: τ = {finest_bal[0]:.1f}  "
          f"({finest_bal[2]*100:.1f}%)")

    # ---------- 逐类看校正效果 ----------
    tau_use = finest_bal[0]
    print()
    print("=" * 84)
    print(f"τ={tau_use:.1f} 时的逐类效果（P1）")
    print("=" * 84)
    yt, lo = data["P1"]
    for label, adj in (("校正前", lo),
                       (f"校正后(τ={tau_use:.1f})",
                        apply_prior(lo, priors, tau_use))):
        yp = adj.argmax(1)
        print(f"\n  【{label}】预测分布：")
        cnt = np.bincount(yp, minlength=N_CLASS)
        for i in range(N_CLASS):
            if cnt[i] > 0:
                print(f"    {UNIFIED_CN[i]:<4} 预测 {cnt[i]:>4} 次  "
                      + "█" * int(cnt[i] / max(1, cnt.max()) * 30))
        print(f"    准确率 {accuracy_score(yt, yp)*100:.1f}%")

    # 保存最优 τ
    with open("raw/prior_tau.txt", "w") as fp:
        fp.write(f"{tau_use:.2f}\n")
        fp.write(",".join(f"{p:.6f}" for p in priors) + "\n")
    print(f"\n✅ 已保存 raw/prior_tau.txt （τ={tau_use:.2f}）")


if __name__ == "__main__":
    main()
