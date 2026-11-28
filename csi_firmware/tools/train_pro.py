# -*- coding: utf-8 -*-
r"""
守望-Net Pro —— 一流水准训练

在 v3 基础上加入 5 项关键改进：

1. 类别平衡采样（WeightedRandomSampler）
   类别极不均衡：无人 304 vs 行走 4245，不处理会偏向多数类
2. 数据增强
   时间掩码 / 子载波掩码 / 高斯噪声 —— 提升泛化
3. 标签平滑（0.1）—— 防止过拟合
4. 余弦退火 + 预热 —— 稳定收敛
5. DANN 域对抗 alpha 渐进 —— 先学动作，再学域不变

用法:
    python train_pro.py --mode v1 --epochs 25 --bs 96
    python train_pro.py --mode v2 --epochs 30 --bs 64
    python train_pro.py --mode v3 --epochs 25 --bs 96 --save raw/pro_v3.pth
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
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             f1_score)

from unified_dataset import (load_all, csibench_norm, UNIFIED_CN,
                             N_CLASS, WIN, N_SUB)
from shouwangnet_v3 import ShouWangNetV3


def set_seed(s=0):
    np.random.seed(s)
    torch.manual_seed(s)


# ============================================================
# 带数据增强的数据集
# ============================================================
class AugDataset(Dataset):
    def __init__(self, X, y, d, train=True, augment=True):
        self.X = X
        self.y = y
        self.d = d
        self.train = train
        self.augment = augment and train

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = self.X[i].copy()
        if self.augment:
            # ① 时间掩码：随机抹掉 8% 的连续片段
            if np.random.rand() < 0.5:
                T = x.shape[0]
                w = max(2, int(T * 0.08))
                s = np.random.randint(0, T - w)
                x[s:s + w, :] = 0.0
            # ② 子载波掩码：随机抹掉 2 个子载波
            if np.random.rand() < 0.3:
                for _ in range(2):
                    k = np.random.randint(0, x.shape[1])
                    x[:, k] = 0.0
            # ③ 高斯噪声
            if np.random.rand() < 0.5:
                x = x + np.random.randn(*x.shape).astype(np.float32) * 0.02 \
                    * (np.abs(x).max() + 1e-6)

        x = csibench_norm(x.astype(np.float32))
        t = torch.from_numpy(x.astype(np.float32))
        t = t.unsqueeze(0).permute(0, 2, 1)          # [1, K, T]
        return t, int(self.y[i]), int(self.d[i])


def make_balanced_sampler(y):
    """按类别频率倒数加权，让每个类等概率被采到"""
    cls, cnt = np.unique(y, return_counts=True)
    w_cls = 1.0 / cnt.astype(np.float64)
    w_cls = w_cls / w_cls.sum() * len(cls)
    w = np.array([w_cls[list(cls).index(c)] for c in y])
    return WeightedRandomSampler(torch.from_numpy(w).double(),
                                 num_samples=len(y), replacement=True)


def evaluate(net, X, y, d, idx, device, bs=96):
    net.eval()
    ds = AugDataset(X[idx], y[idx], d[idx], train=False)
    dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0)
    yt, yp = [], []
    with torch.no_grad():
        for x, a, _ in dl:
            yp.append(net(x.to(device))["act"].argmax(1).cpu().numpy())
            yt.append(a.numpy())
    return np.concatenate(yt), np.concatenate(yp)


def rep(tag, yt, yp):
    present = sorted(set(yt.tolist()))
    a = accuracy_score(yt, yp)
    b = balanced_accuracy_score(yt, yp)
    f1 = f1_score(yt, yp, average="macro", labels=present, zero_division=0)
    print(f"  {tag:<24} acc={a*100:5.1f}%  平衡={b*100:5.1f}%  "
          f"macroF1={f1:.3f}  (n={len(yt)})")
    return a, b, f1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="v1", choices=["v1", "v2", "v3"])
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--bs", type=int, default=96)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--no-aug", action="store_true")
    ap.add_argument("--no-dann", action="store_true")
    ap.add_argument("--no-balance", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--save", default="")
    args = ap.parse_args()

    set_seed(0)
    torch.set_num_threads(14)
    dev = args.device

    print("=" * 78)
    print(f"守望-Net PRO   模式={args.mode}  轮数={args.epochs}  "
          f"bs={args.bs}  增强={not args.no_aug}  "
          f"DANN={not args.no_dann}  平衡={not args.no_balance}")
    print("=" * 78)

    X, y, d = load_all(verbose=False)
    i_p1 = np.where(d == 0)[0]
    i_p2 = np.where(d == 1)[0]
    i_other = np.where(d >= 2)[0]
    i_d3 = np.where(d == 4)[0]
    print(f"总 {len(y)} 窗口 | P1 {len(i_p1)} | P2 {len(i_p2)} | "
          f"其他 {len(i_other)}")

    if args.mode == "v2":
        tr_idx = i_p1
        desc = "仅 P1"
    elif args.mode == "v1":
        tr_idx = np.concatenate([i_p1, i_other])
        desc = "全部（不含 P2）"
    else:
        tr_idx = np.arange(len(y))
        desc = "全部（含 P2）"

    rng = np.random.default_rng(0)
    perm = rng.permutation(len(tr_idx))
    n_va = max(300, int(len(tr_idx) * 0.1))
    va_idx = tr_idx[perm[:n_va]]
    tr_idx = tr_idx[perm[n_va:]]
    print(f"训练 {desc} → {len(tr_idx)} 窗口（验证 {len(n_va) if False else len(va_idx)}）")

    net = ShouWangNetV3(n_sub=N_SUB, window=WIN, n_class=N_CLASS,
                        n_domain=9,
                        use_domain_head=(not args.no_dann)).to(dev)
    print(f"参数量 {sum(p.numel() for p in net.parameters()):,}")

    tr_ds = AugDataset(X[tr_idx], y[tr_idx], d[tr_idx],
                       train=True, augment=(not args.no_aug))
    va_ds = AugDataset(X[va_idx], y[va_idx], d[va_idx], train=False)

    if args.no_balance:
        tr_loader = DataLoader(tr_ds, batch_size=args.bs, shuffle=True,
                               num_workers=0, drop_last=True)
    else:
        sampler = make_balanced_sampler(y[tr_idx])
        tr_loader = DataLoader(tr_ds, batch_size=args.bs, sampler=sampler,
                               num_workers=0, drop_last=True)
    va_loader = DataLoader(va_ds, batch_size=args.bs, shuffle=False,
                           num_workers=0)

    opt = torch.optim.AdamW(net.parameters(), lr=args.lr,
                            weight_decay=2e-2)
    steps_per_ep = max(1, len(tr_loader))
    total_steps = steps_per_ep * args.epochs
    warmup = int(total_steps * 0.1)

    def lr_at(step):
        if step < warmup:
            return args.lr * (step + 1) / max(1, warmup)
        p = (step - warmup) / max(1, total_steps - warmup)
        return args.lr * 0.5 * (1 + np.cos(np.pi * p))

    ce = nn.CrossEntropyLoss(label_smoothing=0.1)

    best, best_state = -1.0, None
    step = 0
    t_start = time.time()

    for ep in range(args.epochs):
        net.train()
        tot, n = 0.0, 0
        t0 = time.time()
        for x, a, dd in tr_loader:
            step += 1
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            alpha = min(1.0, step / max(1, total_steps * 0.6))

            x, a, dd = x.to(dev), a.to(dev), dd.to(dev)
            out = net(x, grl_alpha=alpha)
            loss = ce(out["act"], a)
            loss = loss + 0.3 * ce(out["pres"], (a != 0).long())
            if not args.no_dann:
                loss = loss + 0.2 * ce(out["domain"], dd)

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            tot += loss.item() * x.size(0)
            n += x.size(0)

        # 验证
        net.eval()
        yt, yp = [], []
        with torch.no_grad():
            for x, a, _ in va_loader:
                yp.append(net(x.to(dev))["act"].argmax(1).cpu().numpy())
                yt.append(a.numpy())
        yt = np.concatenate(yt)
        yp = np.concatenate(yp)
        vacc = accuracy_score(yt, yp)
        vbal = balanced_accuracy_score(yt, yp)
        print(f"  ep{ep+1:>2}/{args.epochs}  loss={tot/max(n,1):.4f}  "
              f"val={vacc*100:5.1f}%  平衡={vbal*100:5.1f}%  "
              f"alpha={alpha:.2f}  ({time.time()-t0:.0f}s)")
        score = (vacc + vbal) / 2
        if score > best:
            best = score
            best_state = {k: v.clone() for k, v in net.state_dict().items()}

    if best_state:
        net.load_state_dict(best_state)
    print(f"\n[训练完成] {time.time()-t_start:.0f}s  最佳综合 {best*100:.1f}%")

    # ---------- 评估 ----------
    print("\n" + "=" * 78)
    print("评估")
    print("=" * 78)
    res = {}
    for tag, idx in (("我们 P1", i_p1),
                     ("⭐ 我们 P2（跨位置）", i_p2),
                     ("3DO d3（跨天）", i_d3)):
        if len(idx) == 0:
            continue
        yt, yp = evaluate(net, X, y, d, idx, dev, args.bs)
        res[tag] = rep(tag, yt, yp)

    if len(i_p2) > 0:
        yt, yp = evaluate(net, X, y, d, i_p2, dev, args.bs)
        print("\n  P2 每类 F1：")
        f1 = f1_score(yt, yp, average=None, labels=range(N_CLASS),
                      zero_division=0)
        for i in sorted(set(yt.tolist())):
            print(f"    {UNIFIED_CN[i]:<4} {f1[i]:.2f}   实际 {int((yt==i).sum()):>4} 段，"
                  f"认对 {int(((yt==i)&(yp==i)).sum()):>4} 段")

    print("\n" + "=" * 78)
    print("对照")
    print("=" * 78)
    print(f"  {'方法':<30}{'跨位置 P1→P2':>16}")
    print("  " + "-" * 48)
    print(f"  {'手工特征 + 随机森林':<30}{'15.2%':>16}")
    print(f"  {'守望-Net v3（50Hz, 100帧）':<30}{'15.5%':>16}")
    p2 = res.get("⭐ 我们 P2（跨位置）")
    if p2:
        print(f"  {'守望-Net PRO（100Hz, 200帧）':<30}{p2[0]*100:>15.1f}%")
    print("=" * 78)

    if args.save:
        torch.save({"state": net.state_dict(), "mode": args.mode,
                    "win": WIN, "n_sub": N_SUB, "res": res}, args.save)
        print(f"\n模型已保存 → {args.save}")


if __name__ == "__main__":
    main()
