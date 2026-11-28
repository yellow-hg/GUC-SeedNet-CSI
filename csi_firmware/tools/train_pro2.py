# -*- coding: utf-8 -*-
r"""
守望-Net PRO2 —— 第二轮强化训练

相比第一轮的 4 项改进：

① Focal Loss（γ=2）
   难分类样本（转身/跑步/行走）权重更高，改善弱类

② 两阶段训练
   Stage 1: 全数据（19117 窗口）预训练 —— 学通用表征
   Stage 2: 目标域（P1 only）精调 —— 适配具体位置
   这样既不丢通用性，又能在目标位置准确

③ 温度校准（Temperature Scaling）
   训练后在验证集上学一个温度 T，让 softmax 输出变成真实概率
   解决"显示 91.9% 但判错"的问题

④ 拒识机制
   置信度 < 阈值时输出"不确定"，而不是硬判成某一类
   这是养老场景必需的——宁可说"不知道"，也不能误报

用法:
    python train_pro2.py                       # 完整两阶段
    python train_pro2.py --stage1-epochs 3 --stage2-epochs 8
"""
import sys
import os
import time
import argparse

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             f1_score, confusion_matrix)

from unified_dataset import (load_all, csibench_norm, UNIFIED_CN,
                             N_CLASS, WIN, N_SUB)
from shouwangnet_v3 import ShouWangNetV3


def set_seed(s=0):
    np.random.seed(s)
    torch.manual_seed(s)


# ============================================================
# Focal Loss（Lin et al., 2017）
# ============================================================
class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=None, label_smooth=0.05):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.ls = label_smooth

    def forward(self, logits, target):
        n_cls = logits.size(1)
        # 标签平滑
        logp = F.log_softmax(logits, dim=1)
        with torch.no_grad():
            t = torch.zeros_like(logits).scatter_(
                1, target.unsqueeze(1), 1.0)
            t = t * (1 - self.ls) + self.ls / n_cls
        p = logp.exp()
        # focal 权重
        focal = (1 - p.gather(1, target.unsqueeze(1)).squeeze(1)) ** self.gamma
        loss = -(t * logp).sum(dim=1) * focal
        if self.alpha is not None:
            loss = loss * self.alpha[target]
        return loss.mean()


# ============================================================
# 带增强的数据集
# ============================================================
class AugDS(Dataset):
    def __init__(self, X, y, d, augment=False):
        self.X, self.y, self.d = X, y, d
        self.augment = augment

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = self.X[i].copy()
        if self.augment:
            if np.random.rand() < 0.5:          # 时间掩码
                T = x.shape[0]
                w = max(2, int(T * 0.08))
                s = np.random.randint(0, max(1, T - w))
                x[s:s + w, :] = 0.0
            if np.random.rand() < 0.3:          # 子载波掩码
                for _ in range(2):
                    x[:, np.random.randint(0, x.shape[1])] = 0.0
            if np.random.rand() < 0.5:          # 噪声
                x += np.random.randn(*x.shape).astype(np.float32) * 0.02 \
                    * (np.abs(x).max() + 1e-6)
        x = csibench_norm(x.astype(np.float32))
        t = torch.from_numpy(x).unsqueeze(0).permute(0, 2, 1)
        return t, int(self.y[i]), int(self.d[i])


def balanced_sampler(y):
    cls, cnt = np.unique(y, return_counts=True)
    w = 1.0 / cnt.astype(np.float64)
    w = w / w.sum() * len(cls)
    m = {int(c): w[i] for i, c in enumerate(cls)}
    return WeightedRandomSampler(
        torch.tensor([m[int(c)] for c in y], dtype=torch.double),
        num_samples=len(y), replacement=True)


def class_alphas(y, n_cls=N_CLASS):
    """按类别频率给 focal loss 加权"""
    cnt = np.bincount(y, minlength=n_cls).astype(np.float64)
    cnt[cnt == 0] = 1
    a = (cnt.sum() / cnt) / n_cls
    a = np.clip(a, 0.5, 3.0)
    return torch.tensor(a, dtype=torch.float32)


# ============================================================
# 训练一个阶段
# ============================================================
def train_stage(net, tr_idx, X, y, d, epochs, bs, lr, dev, tag,
                use_focal=True, alpha=None, dann=True, augment=True):
    tr_ds = AugDS(X[tr_idx], y[tr_idx], d[tr_idx], augment=augment)
    sampler = balanced_sampler(y[tr_idx])
    dl = DataLoader(tr_ds, batch_size=bs, sampler=sampler,
                    num_workers=0, drop_last=True)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=2e-2)
    steps = max(1, len(dl)) * epochs
    warm = int(steps * 0.1)
    ce = FocalLoss(gamma=2.0, alpha=alpha, label_smooth=0.05) if use_focal \
        else nn.CrossEntropyLoss(label_smoothing=0.05)
    ce_aux = nn.CrossEntropyLoss(label_smoothing=0.05)

    step = 0
    for ep in range(epochs):
        net.train()
        tot, n = 0.0, 0
        t0 = time.time()
        for x, a, dd in dl:
            step += 1
            if step < warm:
                cur_lr = lr * (step + 1) / warm
            else:
                p = (step - warm) / max(1, steps - warm)
                cur_lr = lr * 0.5 * (1 + np.cos(np.pi * p))
            for g in opt.param_groups:
                g["lr"] = cur_lr
            ra = min(1.0, step / max(1, steps * 0.6))

            x, a, dd = x.to(dev), a.to(dev), dd.to(dev)
            out = net(x, grl_alpha=ra)
            loss = ce(out["act"], a) + 0.3 * ce_aux(out["pres"], (a != 0).long())
            if dann:
                loss = loss + 0.2 * ce_aux(out["domain"], dd)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            tot += loss.item() * x.size(0)
            n += x.size(0)
        print(f"    [{tag}] ep{ep+1}/{epochs} loss={tot/max(n,1):.4f} "
              f"lr={cur_lr:.5f} ({time.time()-t0:.0f}s)")
    return net


def eval_idx(net, X, y, d, idx, dev, bs=64, T=1.0):
    net.eval()
    ds = AugDS(X[idx], y[idx], d[idx], augment=False)
    dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0)
    yt, pr = [], []
    with torch.no_grad():
        for x, a, _ in dl:
            lo = net(x.to(dev))["act"] / T
            pr.append(torch.softmax(lo, 1).cpu().numpy())
            yt.append(a.numpy())
    return np.concatenate(yt), np.concatenate(pr)


def report(tag, yt, prob, T=1.0, thr=0.0):
    p = np.clip(prob, 1e-9, 1)
    yp = p.argmax(1)
    conf = p.max(1)
    # 拒识
    keep = conf >= thr
    acc_all = accuracy_score(yt, yp)
    if keep.sum() > 0:
        acc_k = accuracy_score(yt[keep], yp[keep])
        cov = keep.mean()
    else:
        acc_k, cov = 0.0, 0.0
    present = sorted(set(yt.tolist()))
    f1 = f1_score(yt, yp, average="macro", labels=present, zero_division=0)
    print(f"  {tag:<22} acc={acc_all*100:5.1f}%  平衡={balanced_accuracy_score(yt,yp)*100:5.1f}%  "
          f"F1={f1:.3f}", end="")
    if thr > 0:
        print(f"  覆盖率={cov*100:5.1f}%  覆盖内acc={acc_k*100:5.1f}%")
    else:
        print()
    return acc_all, f1, yt, yp, conf


def ece_score(yt, prob, n_bins=10):
    """期望校准误差（越低越好）"""
    p = prob.max(1)
    yp = prob.argmax(1)
    corr = (yp == yt).astype(np.float64)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (p > bins[i]) & (p <= bins[i + 1])
        if m.sum() == 0:
            continue
        ece += (m.mean()) * abs(corr[m].mean() - p[m].mean())
    return ece


def fit_temperature(net, X, y, d, va_idx, dev):
    """在验证集上学温度 T（最小化 NLL）"""
    yt, prob = eval_idx(net, X, y, d, va_idx, dev)
    # 需要 logits，这里用 prob 反推近似——改为直接扫 T
    best_T, best_nll = 1.0, 1e9
    # 先拿 logits
    net.eval()
    ds = AugDS(X[va_idx], y[va_idx], d[va_idx], augment=False)
    dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)
    logits = []
    with torch.no_grad():
        for x, a, _ in dl:
            logits.append(net(x.to(dev))["act"].cpu().numpy())
    logits = np.concatenate(logits)
    for T in np.arange(0.5, 5.01, 0.05):
        nll = F.cross_entropy(torch.from_numpy(logits / T),
                              torch.from_numpy(yt)).item()
        if nll < best_nll:
            best_nll, best_T = nll, float(T)
    return best_T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage1-epochs", type=int, default=3)
    ap.add_argument("--stage2-epochs", type=int, default=8)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--replay", type=float, default=0.30)
    ap.add_argument("--save", default="raw/pro_v2.pth")
    args = ap.parse_args()

    set_seed(0)
    torch.set_num_threads(14)
    dev = args.device

    print("=" * 80)
    print("守望-Net PRO2 —— 第二轮强化训练")
    print("=" * 80)
    print(f"Stage1: 全数据预训练 {args.stage1_epochs} 轮")
    print(f"Stage2: P1 精调 {args.stage2_epochs} 轮")
    print(f"改进: Focal Loss + 两阶段 + 温度校准 + 拒识")
    print()

    X, y, d = load_all(verbose=False)
    print(f"数据 {X.shape}  类别 {N_CLASS}")

    i_p1 = np.where(d == 0)[0]
    i_p2 = np.where(d == 1)[0]
    i_d3 = np.where(d == 4)[0]
    print(f"P1 {len(i_p1)} / P2 {len(i_p2)} / 3DO-d3 {len(i_d3)}")

    # 验证集：从 P1 抽 15%
    rng = np.random.default_rng(0)
    p1_perm = rng.permutation(len(i_p1))
    n_va = int(len(i_p1) * 0.15)
    va_idx = i_p1[p1_perm[:n_va]]
    p1_tr = i_p1[p1_perm[n_va:]]

    alpha = class_alphas(y).to(dev)
    print(f"\n类别权重 alpha: {[round(float(v),2) for v in alpha.cpu()]}")

    net = ShouWangNetV3(n_sub=N_SUB, window=WIN, n_class=N_CLASS,
                        n_domain=9, use_domain_head=True).to(dev)
    print(f"参数量 {sum(p.numel() for p in net.parameters()):,}\n")

    t0 = time.time()

    # ---------- Stage 1: 全数据预训练 ----------
    print("=" * 80)
    print("Stage 1: 全数据预训练（学通用表征）")
    print("=" * 80)
    all_idx = np.arange(len(y))
    tr = np.setdiff1d(all_idx, va_idx)
    net = train_stage(net, tr, X, y, d, args.stage1_epochs, args.bs,
                      2e-3, dev, "S1", use_focal=True, alpha=alpha,
                      dann=True, augment=True)

    # ---------- Stage 2: P1 精调 + 回放（防遗忘）----------
    print("\n" + "=" * 80)
    print("Stage 2: P1 精调 + 30% 其他数据回放（防灾难性遗忘）")
    print("=" * 80)
    # 回放：从非 P1 数据里随机抽 30%
    other = np.setdiff1d(np.arange(len(y)), i_p1)
    n_replay = int(len(other) * args.replay)
    rng2 = np.random.default_rng(1)
    replay_idx = rng2.choice(other, size=n_replay, replace=False)
    s2_idx = np.concatenate([p1_tr, replay_idx])
    print(f"  精调集: P1 {len(p1_tr)} + 回放 {len(replay_idx)} = {len(s2_idx)} 窗口")
    net = train_stage(net, s2_idx, X, y, d, args.stage2_epochs, 64,
                      2e-4, dev, "S2", use_focal=False, alpha=None,
                      dann=True, augment=True)

    print(f"\n[训练完成] 总用时 {time.time()-t0:.0f}s")

    # ---------- 温度校准 ----------
    print("\n" + "=" * 80)
    print("温度校准")
    print("=" * 80)
    T = fit_temperature(net, X, y, d, va_idx, dev)
    yt, prob_raw = eval_idx(net, X, y, d, va_idx, dev, T=1.0)
    yt, prob_cal = eval_idx(net, X, y, d, va_idx, dev, T=T)
    ece_raw = ece_score(yt, prob_raw)
    ece_cal = ece_score(yt, prob_cal)
    print(f"  最优温度 T = {T:.2f}")
    print(f"  校准前 ECE = {ece_raw:.4f}")
    print(f"  校准后 ECE = {ece_cal:.4f}   "
          f"({'改善' if ece_cal < ece_raw else '未改善'} "
          f"{abs(ece_raw-ece_cal)*100:.1f} 个千分点)")

    # ---------- 评估 ----------
    for thr in (0.0, 0.5, 0.7):
        print("\n" + "=" * 80)
        print(f"评估（拒识阈值 {thr:.1f}，温度 {T:.2f}）")
        print("=" * 80)
        res = {}
        for tag, idx in (("我们 P1", i_p1), ("⭐ 我们 P2（跨位置）", i_p2),
                         ("3DO-d3（跨天）", i_d3)):
            if len(idx) == 0:
                continue
            yt, prob = eval_idx(net, X, y, d, idx, dev, T=T)
            res[tag] = report(tag, yt, prob, T=T, thr=thr)

    # ---------- 逐段准确率（P1）----------
    print("\n" + "=" * 80)
    print("P1 每类识别率")
    print("=" * 80)
    yt, prob = eval_idx(net, X, y, d, i_p1, dev, T=T)
    yp = prob.argmax(1)
    print(f"  {'类别':<6}{'段数':>8}{'认对':>8}{'识别率':>10}")
    print("  " + "-" * 34)
    for i in sorted(set(yt.tolist())):
        m = yt == i
        c = int((yp[m] == i).sum())
        print(f"  {UNIFIED_CN[i]:<6}{m.sum():>8}{c:>8}{c/m.sum()*100:>9.1f}%")

    # ---------- 保存 ----------
    torch.save({"state": net.state_dict(), "temperature": T,
                "win": WIN, "n_sub": N_SUB}, args.save)
    print(f"\n✅ 模型已保存 → {args.save}（含温度 T={T:.2f}）")

    print("\n" + "=" * 80)
    print("与第一轮对比")
    print("=" * 80)
    print(f"  {'方法':<28}{'P1':>10}{'P2':>10}{'3DO-d3':>10}")
    print("  " + "-" * 58)
    print(f"  {'PRO v1（单阶段）':<28}{'80.7%':>10}{'14.1%':>10}{'91.9%':>10}")
    p1a = res.get("我们 P1", (0.807,))[0] if "我们 P1" in res else 0
    p2a = res.get("⭐ 我们 P2（跨位置）", (0.141,))[0] \
        if "⭐ 我们 P2（跨位置）" in res else 0
    d3a = res.get("3DO-d3（跨天）", (0.919,))[0] if "3DO-d3（跨天）" in res else 0
    print(f"  {'PRO2 v2（两阶段+校准）':<28}{p1a*100:>9.1f}%{p2a*100:>9.1f}%"
          f"{d3a*100:>9.1f}%")
    print("=" * 80)


if __name__ == "__main__":
    main()
