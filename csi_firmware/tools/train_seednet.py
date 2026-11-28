# -*- coding: utf-8 -*-
r"""
SeedNet 完整训练：信号处理 + 骨干 + 自我学习 + AI 判断

流程（与 cnn_v3 配方对齐 + 新增自学习/判断层）：
  Stage 0  MAE 掩码重建预训练（自学习·表示级）
  Stage 1  全数据 8 轮：Focal(act)+coarse+pres+recon+GRL域对抗+SupCon(嵌入)（自学习·度量级）
  Stage 2  P1 精调+35%回放 5 轮
  校准     温度 T + 类质心（漂移检测）+ 拒识阈值 τ（覆盖≥85%）
  评估     四集 acc/平衡/F1/覆盖/内acc + 1-NN 质心识别率（嵌入质量）+ 拒识后精度

用法：F:\newwork\.venv-gpu\Scripts\python.exe train_seednet.py
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from run_super2 import (DS, pretrain_mae, batch_augment, balanced_sampler,
                        class_alphas, get_coarse, FocalLoss, set_seed,
                        load_wifall, WF_DOM)
from unified_dataset import load_all, N_CLASS, WIN, N_SUB
from seednet_model import SeedNet, supcon_loss, load_mae_into_seednet

SEEDS = [0, 17, 42]
WF_DOWN = 1.0
OUT = "seednet"


@torch.no_grad()
def embed_idx(net, X, y, idx, dev, bs=256):
    net.eval()
    embs = []
    for s in range(0, len(idx), bs):
        ii = idx[s:s + bs]
        ds = DS(X[ii], y[ii], np.zeros(len(ii), np.int64))
        dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0)
        for x, _, _ in dl:
            embs.append(net(x.to(dev))["embed"].cpu().numpy())
    return np.vstack(embs)


def train_sup_sc(net, tr_idx, X, y, yco, d, epochs, bs, lr, dev, tag,
                 use_focal=True, alpha=None, dann=True, wf_down=1.0,
                 sc_weight=0.1):
    from torch.utils.data import WeightedRandomSampler
    ds = DS(X[tr_idx], y[tr_idx], d[tr_idx])
    dl = DataLoader(ds, batch_size=bs,
                    sampler=balanced_sampler(y[tr_idx], dom=d[tr_idx],
                                             wf_down=wf_down),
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
            x = batch_augment(x)
            co = yco_t[a.cpu()].to(dev)
            out = net(x, grl_alpha=ra)
            loss = fl(out["act"], a) + 0.3 * ce(out["coarse"], co) \
                + 0.3 * ce(out["pres"], (a != 0).long()) \
                + 0.1 * supcon_loss(out["embed"], a) \
                + 0.1 * F.mse_loss(out["recon"], out["recon_target"])
            if dann and "domain" in out:
                loss = loss + 0.2 * ce(out["domain"], dd)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            tot += loss.item() * x.size(0); n += x.size(0)
        print(f"  [{tag}] ep{ep+1}/{epochs} loss={tot/max(n,1):.4f} "
              f"lr={cur:.5f} ({time.time()-t0:.0f}s)")
    return net


@torch.no_grad()
def eval_probs(net, X, y, idx, dev, T=1.0, bs=64, tta=True):
    from run_super2 import DS as _DS
    net.eval()
    ds = _DS(X[idx], y[idx], np.zeros(len(idx), np.int64))
    dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0)
    yt, pr = [], []
    for x, a, _ in dl:
        xs = [x] + ([torch.flip(x, dims=[3])] if tta else [])
        ps = [torch.softmax(net(xi.to(dev))["act"] / T, 1).cpu().numpy()
              for xi in xs]
        pr.append(np.mean(ps, axis=0)); yt.append(a.numpy())
    return np.concatenate(yt), np.concatenate(pr)


@torch.no_grad()
def eval_embed(net, X, y, idx, centroids, dev, bs=256):
    """1-NN 质心识别率（无分类器，纯嵌入）"""
    z = embed_idx(net, X, y, idx, dev, bs)
    c = F.normalize(torch.from_numpy(centroids), dim=1).numpy()
    zn = z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-9)
    pred = (zn @ c.T).argmax(1)
    return accuracy_score(y[idx], pred)


def fit_abstention(yt_va, pr_va, target_cov=0.85):
    """选最大 τ 使覆盖 ≥ target_cov"""
    conf = pr_va.max(1)
    taus = np.quantile(conf, np.linspace(0, 0.9, 91))
    best_tau = 0.0
    for tau in taus:
        cov = (conf >= tau).mean()
        if cov >= target_cov:
            best_tau = float(tau)
    return best_tau


def run_seed(seed, X, y, yco, d, va_idx, dev):
    print("\n" + "=" * 80)
    print(f"◆ SeedNet 种子 {seed}")
    print("=" * 80)
    set_seed(seed)
    torch.set_num_threads(14)
    t0 = time.time()

    net = SeedNet(n_sub=N_SUB, window=WIN, n_class=N_CLASS,
                  n_coarse=3, n_domain=13).to(dev)
    print(f"  参数量 {net.n_params():,}")

    enc = pretrain_mae(X, 2, 32, dev)
    n_t = load_mae_into_seednet(net, enc)
    print(f"  自监督迁移 {n_t} 组")

    alpha = class_alphas(y).to(dev)
    tr = np.setdiff1d(np.arange(len(y)), va_idx)
    net = train_sup_sc(net, tr, X, y, yco, d, 8, 32, 2e-3, dev, "S1",
                       use_focal=True, alpha=alpha, wf_down=WF_DOWN)

    i_p1 = np.where(d == 0)[0]
    p1_tr = np.setdiff1d(i_p1, va_idx)
    other = np.setdiff1d(np.arange(len(y)), i_p1)
    n_rep = int(len(other) * 0.35)
    rep = np.random.default_rng(seed + 1).choice(other, size=n_rep,
                                                 replace=False)
    s2 = np.concatenate([p1_tr, rep])
    print(f"  S2 精调集 P1 {len(p1_tr)} + 回放 {len(rep)} = {len(s2)}")
    net = train_sup_sc(net, s2, X, y, yco, d, 5, 32, 3e-4, dev, "S2",
                       use_focal=False, wf_down=WF_DOWN)

    # ---- AI 判断层校准 ----
    yt_va, pr_va = eval_probs(net, X, y, va_idx, dev, T=1.0, tta=False)
    lo = torch.from_numpy(np.log(pr_va + 1e-9))
    best_T, best = 1.0, 1e9
    for T in np.arange(0.5, 5.01, 0.05):
        nll = F.cross_entropy(torch.from_numpy(pr_va ** (1 / T)),
                              torch.from_numpy(yt_va)).item()
        if nll < best:
            best, best_T = nll, float(T)
    T = best_T
    tau = fit_abstention(yt_va, pr_va, 0.85)

    tr_all = np.setdiff1d(np.arange(len(y)), va_idx)
    z_tr = embed_idx(net, X, y, tr_all, dev)
    centroids = np.vstack([z_tr[y[tr_all] == c].mean(0)
                           for c in range(N_CLASS)])

    print(f"  温度 T={T:.2f}  拒识 τ={tau:.3f}  总用时 {(time.time()-t0)/60:.1f} 分钟")

    i_p2 = np.where(d == 1)[0]
    i_d3 = np.where(d == 4)[0]
    i_wf = np.where(d == WF_DOM)[0]
    res = {}
    print(f"  {'数据集':<14}{'acc':>9}{'平衡':>9}{'F1':>8}{'覆盖@τ':>9}{'内acc':>9}{'1NN':>8}")
    print("  " + "-" * 66)
    for tag, idx in (("P1", i_p1), ("P2", i_p2), ("3DO-d3", i_d3),
                     ("WiFall", i_wf)):
        if len(idx) == 0:
            continue
        yt, pr = eval_probs(net, X, y, idx, dev, T, tta=True)
        yp = pr.argmax(1)
        present = sorted(set(yt.tolist()))
        conf = pr.max(1); keep = conf >= tau
        a = accuracy_score(yt, yp)
        b = balanced_accuracy_score(yt, yp)
        f = f1_score(yt, yp, average="macro", labels=present,
                     zero_division=0)
        cov = keep.mean()
        ca = accuracy_score(yt[keep], yp[keep]) if keep.sum() else 0.0
        knn1 = eval_embed(net, X, y, idx, centroids, dev)
        res[tag] = dict(acc=a, bal=b, f1=f, cov=float(cov), cacc=float(ca),
                        knn1=float(knn1))
        print(f"  {tag:<14}{a*100:>8.1f}%{b*100:>8.1f}%{f:>8.3f}"
              f"{cov*100:>8.1f}%{ca*100:>8.1f}%{knn1*100:>7.1f}%")

    yt, pr = eval_probs(net, X, y, va_idx, dev, T, tta=True)
    va_f1 = f1_score(yt, pr.argmax(1), average="macro",
                     labels=sorted(set(yt.tolist())), zero_division=0)
    print(f"  验证集宏F1 = {va_f1:.3f}")

    torch.save({"state": net.state_dict(), "temperature": T, "tau": tau,
                "centroids": centroids, "win": WIN, "n_sub": N_SUB,
                "arch": "seednet", "seed": seed, "va_f1": va_f1,
                "results": res},
               f"raw/{OUT}_seed{seed}.pth")
    return net, T, tau, centroids, va_f1, res


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备: {dev}" + (f" ({torch.cuda.get_device_name(0)})"
                            if dev == "cuda" else ""))
    t0 = time.time()
    print("=" * 80)
    print("SeedNet —— 信号处理 + 深度学习 + 自我学习 + AI 判断（三种子）")
    print("=" * 80)

    X, y, d = load_all(verbose=False)
    wf = load_wifall()
    if wf is not None:
        Xw, yw = wf
        X = np.concatenate([X, Xw])
        y = np.concatenate([y, yw])
        d = np.concatenate([d, np.full(len(yw), WF_DOM, np.int64)])
    y = y.astype(np.int64)
    print(f"  数据 {X.shape}  {len(set(y.tolist()))} 类  {len(set(d.tolist()))} 域")

    yco = get_coarse(y)
    i_p1 = np.where(d == 0)[0]
    perm = np.random.default_rng(0).permutation(len(i_p1))
    va_idx = i_p1[perm[:int(len(i_p1) * 0.15)]]

    best = None
    for seed in SEEDS:
        net, T, tau, cen, va_f1, res = run_seed(seed, X, y, yco, d,
                                                va_idx, dev)
        acc3 = np.mean([res[k]["acc"] for k in ("P1", "P2", "3DO-d3")]) * 100
        print(f"  ▶ 种子 {seed}: 三集平均 {acc3:.1f}%  va宏F1 {va_f1:.3f}")
        if best is None or va_f1 > best[1]:
            best = (seed, va_f1, net, T, tau, cen, res)

    seed, va_f1, net, T, tau, cen, res = best
    torch.save({"state": net.state_dict(), "temperature": T, "tau": tau,
                "centroids": cen, "win": WIN, "n_sub": N_SUB,
                "arch": "seednet", "seed": seed, "va_f1": va_f1,
                "results": res},
               f"raw/{OUT}_final.pth")
    print("\n" + "=" * 80)
    print(f"✅ 最优 SeedNet → raw/{OUT}_final.pth（seed={seed}, "
          f"T={T:.2f}, τ={tau:.3f}）")
    print(f"总用时 {(time.time()-t0)/60:.1f} 分钟")
    print("基准：cnn_v3 / super2n / super2wh 的旧协议成绩已作废，见 clean_protocol.py 修正协议结果")
    print("=" * 80)


if __name__ == "__main__":
    main()
