# -*- coding: utf-8 -*-
r"""
守望-Net PRO3 —— 多任务联合强化训练

五任务联合：
    ① 动作 9 类（主）
    ② 粗动作 3 类（静止/运动/跌倒风险，分层）
    ③ 存在 2 类
    ④ CSI 剖面重建（自监督）
    ⑤ 域对抗 8 域（DANN）

损失加权：不确定性加权（自动平衡五个任务）

训练流程：
    Stage 1: 全数据预训练（学通用表征 + 五任务）
    Stage 2: P1 精调 + 45% 回放（适配目标 + 防遗忘）
    Stage 3: 温度校准

用法:
    python train_pro3.py
    python train_pro3.py --s1 3 --s2 8 --replay 0.45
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
from shouwangnet_v4 import (ShouWangNetV4, UncertaintyWeighting,
                            COARSE_MAP, N_COARSE)


def set_seed(s=0):
    np.random.seed(s)
    torch.manual_seed(s)


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=None, ls=0.05):
        super().__init__()
        self.gamma, self.alpha, self.ls = gamma, alpha, ls

    def forward(self, logits, target):
        n_cls = logits.size(1)
        logp = F.log_softmax(logits, dim=1)
        with torch.no_grad():
            t = torch.zeros_like(logits).scatter_(
                1, target.unsqueeze(1), 1.0)
            t = t * (1 - self.ls) + self.ls / n_cls
        p = logp.exp()
        focal = (1 - p.gather(1, target.unsqueeze(1)).squeeze(1)) ** self.gamma
        loss = -(t * logp).sum(dim=1) * focal
        if self.alpha is not None:
            loss = loss * self.alpha[target]
        return loss.mean()


class AugDS(Dataset):
    def __init__(self, X, y, d, augment=False):
        self.X, self.y, self.d = X, y, d
        self.augment = augment

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = self.X[i].copy()
        if self.augment:
            if np.random.rand() < 0.5:
                T = x.shape[0]
                w = max(2, int(T * 0.08))
                s = np.random.randint(0, max(1, T - w))
                x[s:s + w, :] = 0.0
            if np.random.rand() < 0.3:
                for _ in range(2):
                    x[:, np.random.randint(0, x.shape[1])] = 0.0
            if np.random.rand() < 0.5:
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
    cnt = np.bincount(y, minlength=n_cls).astype(np.float64)
    cnt[cnt == 0] = 1
    a = (cnt.sum() / cnt) / n_cls
    return torch.tensor(np.clip(a, 0.5, 3.0), dtype=torch.float32)


def coarse_labels(y):
    return np.array([COARSE_MAP[int(c)] for c in y], dtype=np.int64)


def train_stage(net, uw, tr_idx, X, y, yco, d, epochs, bs, lr, dev, tag,
                use_focal=True, alpha=None, dann=True, augment=True):
    ds = AugDS(X[tr_idx], y[tr_idx], d[tr_idx], augment=augment)
    dl = DataLoader(ds, batch_size=bs, sampler=balanced_sampler(y[tr_idx]),
                    num_workers=0, drop_last=True)
    params = list(net.parameters()) + list(uw.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=2e-2)
    steps = max(1, len(dl)) * epochs
    warm = int(steps * 0.1)
    fl = FocalLoss(gamma=2.0, alpha=alpha) if use_focal \
        else nn.CrossEntropyLoss(label_smoothing=0.05)
    ce = nn.CrossEntropyLoss(label_smoothing=0.05)
    yco_t = torch.from_numpy(yco)

    step = 0
    for ep in range(epochs):
        net.train()
        uw.train()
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
            # 粗类标签
            co = yco_t[a.cpu()].to(dev)

            out = net(x, grl_alpha=ra)
            losses = [
                fl(out["act"], a),
                ce(out["coarse"], co),
                ce(out["pres"], (a != 0).long()),
            ]
            if "recon" in out:
                losses.append(F.mse_loss(out["recon"], out["recon_target"]))
            if dann and "domain" in out:
                losses.append(ce(out["domain"], dd))
            loss = uw(losses)

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            tot += loss.item() * x.size(0)
            n += x.size(0)
        print(f"    [{tag}] ep{ep+1}/{epochs} loss={tot/max(n,1):.4f} "
              f"lr={cur:.5f} ({time.time()-t0:.0f}s)")
    return net, uw


def eval_idx(net, X, y, d, idx, dev, T=1.0, bs=64):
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


def cov_acc(yt, prob, thr):
    yp = prob.argmax(1)
    conf = prob.max(1)
    keep = conf >= thr
    if keep.sum() == 0:
        return 0.0, 0.0
    return keep.mean(), accuracy_score(yt[keep], yp[keep])


def fit_T(net, X, y, d, va_idx, dev):
    net.eval()
    ds = AugDS(X[va_idx], y[va_idx], d[va_idx], augment=False)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s1", type=int, default=3)
    ap.add_argument("--s2", type=int, default=8)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--replay", type=float, default=0.45)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--save", default="raw/pro_v3.pth")
    args = ap.parse_args()

    set_seed(0)
    torch.set_num_threads(14)
    dev = args.device

    print("=" * 82)
    print("守望-Net PRO3 —— 五任务联合强化训练")
    print("=" * 82)
    print(f"Stage1 {args.s1} 轮 / Stage2 {args.s2} 轮 / 回放 {args.replay:.0%}")

    X, y, d = load_all(verbose=False)
    yco = coarse_labels(y)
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
    net = ShouWangNetV4(n_sub=N_SUB, window=WIN, n_class=N_CLASS,
                        n_coarse=N_COARSE).to(dev)
    uw = UncertaintyWeighting(5).to(dev)
    print(f"参数量 {net.n_params():,} + 不确定性权重 5")

    t0 = time.time()
    # ---- Stage 1 ----
    print("\n" + "=" * 82)
    print("Stage 1: 全数据预训练（五任务）")
    print("=" * 82)
    all_idx = np.arange(len(y))
    tr = np.setdiff1d(all_idx, va_idx)
    net, uw = train_stage(net, uw, tr, X, y, yco, d, args.s1, args.bs,
                          2e-3, dev, "S1", use_focal=True, alpha=alpha,
                          dann=True, augment=True)
    print(f"  不确定性权重: {[round(float(v),3) for v in uw.log_sigma.detach().cpu()]}")

    # ---- Stage 2 ----
    print("\n" + "=" * 82)
    print("Stage 2: P1 精调 + 回放")
    print("=" * 82)
    other = np.setdiff1d(np.arange(len(y)), i_p1)
    n_rep = int(len(other) * args.replay)
    rng2 = np.random.default_rng(1)
    rep_idx = rng2.choice(other, size=n_rep, replace=False)
    s2 = np.concatenate([p1_tr, rep_idx])
    print(f"  精调集: P1 {len(p1_tr)} + 回放 {len(rep_idx)} = {len(s2)}")
    net, uw = train_stage(net, uw, s2, X, y, yco, d, args.s2, 64,
                          3e-4, dev, "S2", use_focal=False, alpha=None,
                          dann=True, augment=True)

    print(f"\n[训练完成] {time.time()-t0:.0f}s")

    # ---- 温度校准 ----
    print("\n" + "=" * 82)
    print("温度校准")
    print("=" * 82)
    T = fit_T(net, X, y, d, va_idx, dev)
    print(f"  最优温度 T = {T:.2f}")

    # ---- 评估 ----
    print("\n" + "=" * 82)
    print("评估")
    print("=" * 82)
    print(f"  {'数据集':<20}{'acc':>9}{'平衡':>9}{'F1':>8}", end="")
    for thr in (0.5, 0.7):
        print(f"{'覆盖@'+str(thr):>10}{'内acc':>9}", end="")
    print()
    print("  " + "-" * 76)

    res = {}
    for tag, idx in (("我们 P1", i_p1), ("⭐ P2（跨位置）", i_p2),
                     ("3DO-d3（跨天）", i_d3)):
        if len(idx) == 0:
            continue
        yt, prob = eval_idx(net, X, y, d, idx, dev, T)
        yp = prob.argmax(1)
        present = sorted(set(yt.tolist()))
        a = accuracy_score(yt, yp)
        b = balanced_accuracy_score(yt, yp)
        f1 = f1_score(yt, yp, average="macro", labels=present,
                      zero_division=0)
        res[tag] = a
        line = f"  {tag:<20}{a*100:>8.1f}%{b*100:>8.1f}%{f1:>8.3f}"
        for thr in (0.5, 0.7):
            c, ca = cov_acc(yt, prob, thr)
            line += f"{c*100:>9.1f}%{ca*100:>8.1f}%"
        print(line)

    # P1 每类
    print("\n" + "=" * 82)
    print("P1 每类识别率")
    print("=" * 82)
    yt, prob = eval_idx(net, X, y, d, i_p1, dev, T)
    yp = prob.argmax(1)
    print(f"  {'类别':<6}{'段数':>8}{'认对':>8}{'识别率':>10}")
    print("  " + "-" * 34)
    for i in sorted(set(yt.tolist())):
        m = yt == i
        c = int((yp[m] == i).sum())
        print(f"  {UNIFIED_CN[i]:<6}{m.sum():>8}{c:>8}{c/m.sum()*100:>9.1f}%")

    # 保存
    torch.save({"state": net.state_dict(), "temperature": T,
                "win": WIN, "n_sub": N_SUB, "arch": "v4"}, args.save)
    print(f"\n✅ 已保存 {args.save}（T={T:.2f}）")

    # 对比
    print("\n" + "=" * 82)
    print("四版对比")
    print("=" * 82)
    print(f"  {'版本':<22}{'P1':>10}{'P2':>10}{'3DO-d3':>10}{'平均':>10}")
    print("  " + "-" * 62)
    print(f"  {'v1 单阶段':<22}{'80.7%':>10}{'14.1%':>10}{'91.9%':>10}{'62.2%':>10}")
    print(f"  {'v2 两阶段无回放':<22}{'73.7%':>10}{'29.4%':>10}{'15.9%':>10}{'39.7%':>10}")
    print(f"  {'v2b 两阶段+回放':<22}{'65.6%':>10}{'55.7%':>10}{'80.8%':>10}{'67.4%':>10}")
    p1 = res.get("我们 P1", 0)
    p2 = res.get("⭐ P2（跨位置）", 0)
    p3 = res.get("3DO-d3（跨天）", 0)
    print(f"  {'v3 五任务联合':<22}{p1*100:>9.1f}%{p2*100:>9.1f}%"
          f"{p3*100:>9.1f}%{np.mean([p1,p2,p3])*100:>9.1f}%")
    print("=" * 82)


if __name__ == "__main__":
    main()
