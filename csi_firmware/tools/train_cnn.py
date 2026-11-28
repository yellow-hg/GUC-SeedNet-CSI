# -*- coding: utf-8 -*-
r"""
CSI-CNN 训练 —— 深度学习 + 自监督 + 迁移

三阶段：
  Stage 0: 【自监督预训练】掩码重建，不用任何标签
           —— "AI 自我学习"：先学会 CSI 长什么样
  Stage 1: 【有监督训练】全数据 9 类
  Stage 2: 【目标域精调】P1 + 回放
  Stage 3: 温度校准

用法:
    python train_cnn.py                       # 完整三阶段
    python train_cnn.py --skip-mae            # 跳过自监督
    python train_cnn.py --s1 8 --s2 6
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
                             f1_score)

from unified_dataset import (load_all, csibench_norm, UNIFIED_CN,
                             N_CLASS, WIN, N_SUB)
from cnn_model import CSICNN, CSIMAE
from cnn_ms import MSCNN
from shouwangnet_v4 import COARSE_MAP, N_COARSE


def set_seed(s=0):
    np.random.seed(s)
    torch.manual_seed(s)


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=None, ls=0.05):
        super().__init__()
        self.gamma, self.alpha, self.ls = gamma, alpha, ls

    def forward(self, logits, target):
        n = logits.size(1)
        logp = F.log_softmax(logits, 1)
        with torch.no_grad():
            t = torch.zeros_like(logits).scatter_(
                1, target.unsqueeze(1), 1.0)
            t = t * (1 - self.ls) + self.ls / n
        p = logp.exp()
        focal = (1 - p.gather(1, target.unsqueeze(1)).squeeze(1)) ** self.gamma
        loss = -(t * logp).sum(1) * focal
        if self.alpha is not None:
            loss = loss * self.alpha[target]
        return loss.mean()


class DS(Dataset):
    """CSI 数据集，支持增强与掩码（自监督用）"""
    def __init__(self, X, y, d, augment=False, mask=False):
        self.X, self.y, self.d = X, y, d
        self.augment = augment
        self.mask = mask

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = self.X[i].copy()
        if self.augment and False:   # 逐样本增强太慢，改到批级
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


class MAEDS(Dataset):
    """自监督数据集：返回 (输入, 完整目标)"""
    def __init__(self, X):
        self.X = X

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        x = self.X[i].copy()
        full = csibench_norm(x.astype(np.float32))
        # 随机遮掉 40% 的时间片段和 30% 的子载波
        xm = full.copy()
        T, K = xm.shape
        n_t = max(1, int(T * 0.4))
        s = np.random.randint(0, max(1, T - n_t))
        xm[s:s + n_t, :] = 0.0
        n_k = max(1, int(K * 0.3))
        ks = np.random.choice(K, n_k, replace=False)
        xm[:, ks] = 0.0
        ti = torch.from_numpy(xm).unsqueeze(0).permute(0, 2, 1)
        to = torch.from_numpy(full).unsqueeze(0).permute(0, 2, 1)
        return ti, to


def batch_augment(x):
    """批级张量增强（比逐样本快 10 倍以上）"""
    B, C, K, T = x.shape
    # 时间掩码（整批一起）
    if np.random.rand() < 0.5:
        w = max(2, int(T * 0.08))
        s = np.random.randint(0, max(1, T - w))
        x[:, :, :, s:s + w] = 0.0
    # 子载波掩码
    if np.random.rand() < 0.3:
        for _ in range(2):
            k = np.random.randint(0, K)
            x[:, :, k, :] = 0.0
    # 高斯噪声
    if np.random.rand() < 0.5:
        amp = x.abs().max().item() + 1e-6
        x = x + torch.randn_like(x) * 0.02 * amp
    return x


def balanced_sampler(y):
    cls, cnt = np.unique(y, return_counts=True)
    w = 1.0 / cnt.astype(np.float64)
    w = w / w.sum() * len(cls)
    m = {int(c): w[i] for i, c in enumerate(cls)}
    return WeightedRandomSampler(
        torch.tensor([m[int(c)] for c in y], dtype=torch.double),
        num_samples=len(y), replacement=True)


def class_alphas(y, n_cls=N_CLASS):
    cnt = np.bincount(y, minlength=n_cls).astype(np.float64)
    cnt[cnt == 0] = 1
    return torch.tensor(np.clip((cnt.sum() / cnt) / n_cls, 0.5, 3.0),
                        dtype=torch.float32)


# ---------------- Stage 0: 自监督 ----------------
def pretrain_mae(X, epochs, bs, dev):
    print("\n" + "=" * 80)
    print("Stage 0: 自监督预训练（掩码重建，不用标签）")
    print("=" * 80)
    ds = MAEDS(X)
    dl = DataLoader(ds, batch_size=bs, shuffle=True,
                    num_workers=0, drop_last=True)
    model = CSIMAE(n_sub=N_SUB, window=WIN).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"  MAE 参数量 {n_par:,}，训练样本 {len(ds)}")
    for ep in range(epochs):
        model.train()
        tot, n = 0.0, 0
        t0 = time.time()
        for xm, full in dl:
            xm, full = xm.to(dev), full.to(dev)
            rec = model(xm)
            # 输入是 [B,1,K,T]，输出是 [B,1,T,K] → 转回来对比
            rec_kt = rec.permute(0, 1, 3, 2)
            loss = F.mse_loss(rec_kt, full)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item() * xm.size(0)
            n += xm.size(0)
        print(f"  ep{ep+1}/{epochs} 重建MSE={tot/max(n,1):.6f} "
              f"({time.time()-t0:.0f}s)")
    # 把编码器权重交给分类模型
    return model.encoder.state_dict()


# ---------------- Stage 1/2: 有监督 ----------------
def train_sup(net, tr_idx, X, y, yco, d, epochs, bs, lr, dev, tag,
              use_focal=True, alpha=None, dann=True, augment=True):
    ds = DS(X[tr_idx], y[tr_idx], d[tr_idx], augment=augment)
    dl = DataLoader(ds, batch_size=bs, sampler=balanced_sampler(y[tr_idx]),
                    num_workers=0, drop_last=True)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=2e-2)
    steps = max(1, len(dl)) * epochs
    warm = int(steps * 0.1)
    fl = FocalLoss(gamma=2.0, alpha=alpha) if use_focal \
        else nn.CrossEntropyLoss(label_smoothing=0.05)
    ce = nn.CrossEntropyLoss(label_smoothing=0.05)
    yco_t = torch.from_numpy(yco)

    step = 0
    for ep in range(epochs):
        net.train()
        tot, n = 0.0, 0
        t0 = time.time()
        for x, a, dd in dl:
            step += 1
            if step < warm:
                cur = lr * (step + 1) / warm
            else:
                p = (step - warm) / max(1, steps - warm)
                cur = lr * 0.5 * (1 + np.cos(np.pi * p))
            for g in opt.param_groups:
                g["lr"] = cur
            ra = min(1.0, step / max(1, steps * 0.6))
            x, a, dd = x.to(dev), a.to(dev), dd.to(dev)
            if augment:
                x = batch_augment(x)
            co = yco_t[a.cpu()].to(dev)

            out = net(x, grl_alpha=ra)
            loss = fl(out["act"], a) + 0.3 * ce(out["coarse"], co) \
                + 0.3 * ce(out["pres"], (a != 0).long())
            if "recon" in out:
                loss = loss + 0.1 * F.mse_loss(out["recon"],
                                               out["recon_target"])
            if dann and "domain" in out:
                loss = loss + 0.2 * ce(out["domain"], dd)

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            tot += loss.item() * x.size(0)
            n += x.size(0)
        print(f"  [{tag}] ep{ep+1}/{epochs} loss={tot/max(n,1):.4f} "
              f"lr={cur:.5f} ({time.time()-t0:.0f}s)")
    return net


def eval_idx(net, X, y, d, idx, dev, T=1.0, bs=64, tta=False):
    net.eval()
    ds = DS(X[idx], y[idx], d[idx], augment=False)
    dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0)
    yt, pr = [], []
    with torch.no_grad():
        for x, a, _ in dl:
            xs = [x]
            if tta:                       # 测试时增强：时间翻转
                xs.append(torch.flip(x, dims=[3]))
            ps = []
            for xi in xs:
                lo = net(xi.to(dev))["act"] / T
                ps.append(torch.softmax(lo, 1).cpu().numpy())
            pr.append(np.mean(ps, axis=0))
            yt.append(a.numpy())
    return np.concatenate(yt), np.concatenate(pr)


def cov_acc(yt, prob, thr):
    keep = prob.max(1) >= thr
    if keep.sum() == 0:
        return 0.0, 0.0
    return keep.mean(), accuracy_score(yt[keep], prob.argmax(1)[keep])


def fit_T(net, X, y, d, va_idx, dev):
    net.eval()
    ds = DS(X[va_idx], y[va_idx], d[va_idx], augment=False)
    dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)
    lo, yt = [], []
    with torch.no_grad():
        for x, a, _ in dl:
            lo.append(net(x.to(dev))["act"].cpu().numpy())
            yt.append(a.numpy())
    lo = np.concatenate(lo)
    yt = np.concatenate(yt)
    best_T, best = 1.0, 1e9
    for T in np.arange(0.5, 5.01, 0.05):
        nll = F.cross_entropy(torch.from_numpy(lo / T),
                              torch.from_numpy(yt)).item()
        if nll < best:
            best, best_T = nll, float(T)
    return best_T


def get_coarse(y):
    return np.array([COARSE_MAP[int(c)] for c in y], dtype=np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mae", type=int, default=2)
    ap.add_argument("--s1", type=int, default=8)
    ap.add_argument("--s2", type=int, default=5)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--replay", type=float, default=0.35)
    ap.add_argument("--skip-mae", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--arch", default="cnn", choices=["cnn","ms"])
    ap.add_argument("--save", default="raw/cnn_v1.pth")
    args = ap.parse_args()

    set_seed(0)
    torch.set_num_threads(14)
    dev = args.device

    print("=" * 80)
    print("CSI-CNN 训练（卷积 + 自监督 + 迁移）")
    print("=" * 80)
    print(f"MAE {args.mae} 轮 / 有监督 {args.s1} 轮 / 精调 {args.s2} 轮")

    X, y, d = load_all(verbose=False)
    yco = get_coarse(y)
    i_p1 = np.where(d == 0)[0]
    i_p2 = np.where(d == 1)[0]
    i_d3 = np.where(d == 4)[0]
    print(f"数据 {X.shape}  P1 {len(i_p1)} / P2 {len(i_p2)} / 3DO-d3 {len(i_d3)}")

    rng = np.random.default_rng(0)
    perm = rng.permutation(len(i_p1))
    n_va = int(len(i_p1) * 0.15)
    va_idx = i_p1[perm[:n_va]]
    p1_tr = i_p1[perm[n_va:]]

    alpha = class_alphas(y).to(dev)
    if args.arch == "ms":
        net = MSCNN(n_sub=N_SUB, window=WIN, n_class=N_CLASS,
                    n_coarse=N_COARSE, n_domain=12).to(dev)
    else:
        net = CSICNN(n_sub=N_SUB, window=WIN, n_class=N_CLASS,
                     n_coarse=N_COARSE, n_domain=12).to(dev)
    print(f"分类模型参数量 {net.n_params():,}")

    t0 = time.time()

    # ---- Stage 0: 自监督 ----
    if not args.skip_mae:
        enc = pretrain_mae(X, args.mae, args.bs, dev)
        # 只加载能对上的键（encoder 结构一致）
        # 只迁移形状匹配的权重（跳过分类头等尺寸变化的）
        cur = net.state_dict()
        filt = {k: v for k, v in enc.items()
                if k in cur and tuple(v.shape) == tuple(cur[k].shape)}
        skipped = [k for k in enc if k not in filt]
        missing, unexpected = net.load_state_dict(filt, strict=False)
        matched = len(filt)
        print(f"\n  自监督权重迁移: {matched} 个参数组已加载，"
              f"跳过 {len(skipped)} 个（形状不匹配）")
        if skipped:
            print(f"    跳过: {skipped[:5]}")
    else:
        print("\n  跳过自监督预训练")

    # ---- Stage 1: 有监督 ----
    print("\n" + "=" * 80)
    print("Stage 1: 全数据有监督训练")
    print("=" * 80)
    tr = np.setdiff1d(np.arange(len(y)), va_idx)
    net = train_sup(net, tr, X, y, yco, d, args.s1, args.bs, 2e-3, dev,
                    "S1", use_focal=True, alpha=alpha, dann=True)

    # ---- Stage 2: 精调 + 回放 ----
    print("\n" + "=" * 80)
    print("Stage 2: P1 精调 + 回放")
    print("=" * 80)
    other = np.setdiff1d(np.arange(len(y)), i_p1)
    n_rep = int(len(other) * args.replay)
    rng2 = np.random.default_rng(1)
    rep = rng2.choice(other, size=n_rep, replace=False)
    s2 = np.concatenate([p1_tr, rep])
    print(f"  精调集 P1 {len(p1_tr)} + 回放 {len(rep)} = {len(s2)}")
    net = train_sup(net, s2, X, y, yco, d, args.s2, args.bs, 3e-4, dev,
                    "S2", use_focal=False, dann=True)

    print(f"\n[训练完成] {time.time()-t0:.0f}s")

    # ---- 温度校准 ----
    T = fit_T(net, X, y, d, va_idx, dev)
    print(f"\n温度校准: T = {T:.2f}")

    # ---- 评估 ----
    print("\n" + "=" * 80)
    print("评估（含 TTA）")
    print("=" * 80)
    print(f"  {'数据集':<18}{'acc':>9}{'平衡':>9}{'F1':>8}"
          f"{'覆盖@0.6':>11}{'内acc':>9}")
    print("  " + "-" * 66)
    res = {}
    for tag, idx in (("我们 P1", i_p1), ("⭐ P2（跨位置）", i_p2),
                     ("3DO-d3（跨天）", i_d3)):
        if len(idx) == 0:
            continue
        yt, prob = eval_idx(net, X, y, d, idx, dev, T, tta=True)
        yp = prob.argmax(1)
        present = sorted(set(yt.tolist()))
        a = accuracy_score(yt, yp)
        b = balanced_accuracy_score(yt, yp)
        f = f1_score(yt, yp, average="macro", labels=present,
                     zero_division=0)
        c, ca = cov_acc(yt, prob, 0.6)
        res[tag] = a
        print(f"  {tag:<18}{a*100:>8.1f}%{b*100:>8.1f}%{f:>8.3f}"
              f"{c*100:>10.1f}%{ca*100:>8.1f}%")

    # P1 每类
    print("\nP1 每类识别率")
    yt, prob = eval_idx(net, X, y, d, i_p1, dev, T, tta=True)
    yp = prob.argmax(1)
    for i in sorted(set(yt.tolist())):
        m = yt == i
        c = int((yp[m] == i).sum())
        print(f"  {UNIFIED_CN[i]:<6}{m.sum():>6} 段  "
              f"认对 {c:>4}  {c/m.sum()*100:>6.1f}%")

    torch.save({"state": net.state_dict(), "temperature": T,
                "win": WIN, "n_sub": N_SUB, "arch": "cnn"}, args.save)
    print(f"\n✅ 已保存 {args.save}（T={T:.2f}）")

    print("\n" + "=" * 80)
    print("五版对比")
    print("=" * 80)
    print(f"  {'版本':<24}{'P1':>10}{'P2':>10}{'3DO':>10}{'平均':>10}")
    print("  " + "-" * 64)
    print(f"  {'v1 Transformer 单阶段':<24}{'80.7%':>10}{'14.1%':>10}{'91.9%':>10}{'62.2%':>10}")
    print(f"  {'v2b Transformer 两阶段':<24}{'65.6%':>10}{'55.7%':>10}{'80.8%':>10}{'67.4%':>10}")
    print(f"  {'v3 Transformer 五任务':<24}{'59.1%':>10}{'53.7%':>10}{'77.4%':>10}{'63.4%':>10}")
    print(f"  {'集成(geo v1+v2b+v3)':<24}{'74.7%':>10}{'51.7%':>10}{'90.1%':>10}{'72.2%':>10}")
    p1 = res.get("我们 P1", 0)
    p2 = res.get("⭐ P2（跨位置）", 0)
    p3 = res.get("3DO-d3（跨天）", 0)
    print(f"  {'CNN + 自监督（本轮）':<24}{p1*100:>9.1f}%{p2*100:>9.1f}%"
          f"{p3*100:>9.1f}%{np.mean([p1,p2,p3])*100:>9.1f}%")
    print("=" * 80)


if __name__ == "__main__":
    main()
