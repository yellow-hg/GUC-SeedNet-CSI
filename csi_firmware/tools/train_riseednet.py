# -*- coding: utf-8 -*-
r"""
RuSeedNet 训练：RuView 四优点 × cnn_v3 配方 × SeedNet 自学习

  Stage 0  MAE 预训练（自学习·表示级）
  Stage 1  全数据 8 轮（Focal+coarse+pres+recon+GRL+SupCon；无适配器）
           → 结束时估计 Fisher 信息（EWC 锁）
  Stage 2  P1 精调+35% 回放 5 轮：room=0 适配器 + EWC 惩罚（防灾难遗忘）
  校准     温度 T / 拒识 τ / 类质心（按部署配置 = P1 房间适配器开启）
  评估     四集；P1 同时报 base / adapter 两口径；相干门接受率；
           1-NN 质心识别率（自学习嵌入质量）；生命体征 DSP 自检

用法：F:\newwork\.venv-gpu\Scripts\python.exe train_riseednet.py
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
from train_seednet import fit_abstention
from riseednet_model import (RuSeedNet, load_mae_into_riseednet, EWCHelper,
                             coherence_score, breathing_bpm, heart_rate_bpm)

SEEDS = [0, 17, 42]
WF_DOWN = 1.0
OUT = "riseednet2"
EWC_LAM = 30.0
LORA_LR = 1e-2


@torch.no_grad()
def eval_probs(net, X, y, idx, dev, T=1.0, bs=64, tta=True, room=None):
    """返回 (真值, 概率, 相干门接受数组)——相干门为尺度不变版，归一化窗可用"""
    net.eval()
    ds = DS(X[idx], y[idx], np.zeros(len(idx), np.int64))
    dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0)
    yt, pr, ok = [], [], []
    for x, a, _ in dl:
        xs = [x] + ([torch.flip(x, dims=[3])] if tta else [])
        ps = [torch.softmax(net(xi.to(dev), room=room)["act"] / T, 1)
              .cpu().numpy() for xi in xs]
        pr.append(np.mean(ps, axis=0)); yt.append(a.numpy())
        for b in x:
            ok.append(coherence_score(b[0].cpu().numpy().T)["accept"])
    return np.concatenate(yt), np.concatenate(pr), np.array(ok)


@torch.no_grad()
def embed_idx_room(net, X, y, idx, centroids, dev, bs=256, room=None):
    net.eval()
    embs = []
    for s in range(0, len(idx), bs):
        ii = idx[s:s + bs]
        ds = DS(X[ii], y[ii], np.zeros(len(ii), np.int64))
        dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0)
        for x, _, _ in dl:
            embs.append(net(x.to(dev), room=room)["embed"].cpu().numpy())
    z = np.vstack(embs)
    c = F.normalize(torch.from_numpy(centroids), dim=1).numpy()
    zn = z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-9)
    pred = (zn @ c.T).argmax(1)
    return accuracy_score(y[idx], pred)


@torch.no_grad()
def coherence_accept_rate(net, X, y, idx, dev, n=200):
    """相干门接受率（对每集合抽样 n 窗）"""
    net.eval()
    acc = []
    ii = idx[:min(n, len(idx))]
    ds = DS(X[ii], y[ii], np.zeros(len(ii), np.int64))
    dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)
    for x, _, _ in dl:
        for b in x:                       # 回到 numpy 原始幅度口径不可得（已归一化）
            a = b[0].cpu().numpy().T      # [T,K]（归一化口径，仅统计离群结构）
            acc.append(coherence_score(a)["accept"])
    return float(np.mean(acc)) if acc else 0.0


def train_stage(net, tr_idx, X, y, yco, d, epochs, bs, lr, dev, tag,
                use_focal=True, alpha=None, dann=True, wf_down=1.0,
                sc_weight=0.1, room=None, ewc: EWCHelper | None = None,
                lora_lr: float | None = None):
    ds = DS(X[tr_idx], y[tr_idx], d[tr_idx])
    dl = DataLoader(ds, batch_size=bs,
                    sampler=balanced_sampler(y[tr_idx], dom=d[tr_idx],
                                             wf_down=wf_down),
                    num_workers=0, drop_last=True)
    groups = [{"params": [p for n, p in net.named_parameters()
                          if not n.startswith("lora.")], "lr": lr}]
    if room is not None and lora_lr is not None:
        groups.append({"params": [p for n, p in net.named_parameters()
                                  if n.startswith("lora.")],
                       "lr": lora_lr})
    opt = torch.optim.AdamW(groups, weight_decay=2e-2)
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
            out = net(x, grl_alpha=ra, room=room)
            loss = fl(out["act"], a) + 0.3 * ce(out["coarse"], co) \
                + 0.3 * ce(out["pres"], (a != 0).long()) \
                + 0.1 * supcon_loss_(out["embed"], a) \
                + 0.1 * F.mse_loss(out["recon"], out["recon_target"])
            if dann and "domain" in out:
                loss = loss + 0.2 * ce(out["domain"], dd)
            if ewc is not None:
                loss = loss + ewc.penalty(net)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            tot += loss.item() * x.size(0); n += x.size(0)
        print(f"  [{tag}] ep{ep+1}/{epochs} loss={tot/max(n,1):.4f} "
              f"lr={cur:.5f} ({time.time()-t0:.0f}s)")
    return net


def supcon_loss_(z, labels, temperature=0.1):
    from seednet_model import supcon_loss
    return supcon_loss(z, labels, temperature)


@torch.no_grad()
def fit_temperature(net, X, y, va_idx, dev, room=None):
    _, pr, _ = eval_probs(net, X, y, va_idx, dev, T=1.0, tta=False, room=room)
    yt = y[va_idx]
    best_T, best = 1.0, 1e9
    for T in np.arange(0.5, 5.01, 0.05):
        nll = F.cross_entropy(torch.from_numpy(pr ** (1 / T)),
                              torch.from_numpy(yt)).item()
        if nll < best:
            best, best_T = nll, float(T)
    return best_T


@torch.no_grad()
def centroids_of(net, X, y, tr_all, dev, room=None, bs=256):
    net.eval()
    embs = []
    for s in range(0, len(tr_all), bs):
        ii = tr_all[s:s + bs]
        ds = DS(X[ii], y[ii], np.zeros(len(ii), np.int64))
        dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0)
        for x, _, _ in dl:
            embs.append(net(x.to(dev), room=room)["embed"].cpu().numpy())
    z = np.vstack(embs)
    return np.vstack([z[y[tr_all] == c].mean(0) for c in range(N_CLASS)])


def run_seed(seed, X, y, yco, d, va_idx, dev):
    print("\n" + "=" * 80)
    print(f"◆ RuSeedNet 种子 {seed}")
    print("=" * 80)
    set_seed(seed)
    torch.set_num_threads(14)
    t0 = time.time()

    net = RuSeedNet(n_sub=N_SUB, window=WIN, n_class=N_CLASS,
                    n_coarse=3, n_domain=13).to(dev)
    print(f"  参数量 {net.n_params():,}")

    enc = pretrain_mae(X, 2, 32, dev)
    n_t = load_mae_into_riseednet(net, enc)
    print(f"  自监督迁移 {n_t} 组")

    alpha = class_alphas(y).to(dev)
    tr = np.setdiff1d(np.arange(len(y)), va_idx)
    net = train_stage(net, tr, X, y, yco, d, 8, 32, 2e-3, dev, "S1",
                      use_focal=True, alpha=alpha, room=None)

    ewc = EWCHelper(lam=EWC_LAM)
    ewc.register(net, X, y, tr, dev, n_batch=30, bs=32)
    print("  EWC Fisher 信息已锁定（骨干参数）")

    i_p1 = np.where(d == 0)[0]
    p1_tr = np.setdiff1d(i_p1, va_idx)
    other = np.setdiff1d(np.arange(len(y)), i_p1)
    n_rep = int(len(other) * 0.35)
    rep = np.random.default_rng(seed + 1).choice(other, size=n_rep,
                                                 replace=False)
    s2 = np.concatenate([p1_tr, rep])
    print(f"  S2 精调集 P1 {len(p1_tr)} + 回放 {len(rep)} = {len(s2)}"
          f"（room=0 适配器 + EWC）")
    net = train_stage(net, s2, X, y, yco, d, 5, 32, 3e-4, dev, "S2",
                      use_focal=False, room=0, ewc=ewc, lora_lr=LORA_LR)

    # ---- 部署配置校准（P1 房间 = 适配器开启）----
    T = fit_temperature(net, X, y, va_idx, dev, room=0)
    _, pr_va, _ = eval_probs(net, X, y, va_idx, dev, T=T, tta=False, room=0)
    tau = fit_abstention(y[va_idx], pr_va, 0.85)
    tr_all = np.setdiff1d(np.arange(len(y)), va_idx)
    cen = centroids_of(net, X, y, tr_all, dev, room=0)
    print(f"  温度 T={T:.2f}  拒识 τ={tau:.3f}  总用时 {(time.time()-t0)/60:.1f} 分钟")

    # ---- 评估 ----
    i_p2 = np.where(d == 1)[0]
    i_d3 = np.where(d == 4)[0]
    i_wf = np.where(d == WF_DOM)[0]
    res = {}
    print(f"  {'数据集':<16}{'acc':>9}{'平衡':>9}{'F1':>8}{'覆盖@τ':>9}"
          f"{'内acc':>9}{'1NN':>8}{'相干门':>9}{'联门内acc':>10}")
    print("  " + "-" * 84)
    sets = [("P1", i_p1, 0), ("P1-base", i_p1, None), ("P2", i_p2, None),
            ("3DO-d3", i_d3, None), ("WiFall", i_wf, None)]
    for tag, idx, room in sets:
        if len(idx) == 0:
            continue
        yt, pr, ok = eval_probs(net, X, y, idx, dev, T, tta=True, room=room)
        yp = pr.argmax(1)
        present = sorted(set(yt.tolist()))
        conf = pr.max(1); keep = conf >= tau
        dual = keep & ok                     # 置信门 ∧ 相干门（双门联动）
        a = accuracy_score(yt, yp)
        b = balanced_accuracy_score(yt, yp)
        f = f1_score(yt, yp, average="macro", labels=present,
                     zero_division=0)
        cov = keep.mean()
        ca = accuracy_score(yt[keep], yp[keep]) if keep.sum() else 0.0
        da = accuracy_score(yt[dual], yp[dual]) if dual.sum() else 0.0
        kn = embed_idx_room(net, X, y, idx, cen, dev, room=room)
        cr = coherence_accept_rate(net, X, y, idx, dev)
        res[tag] = dict(acc=a, bal=b, f1=f, cov=float(cov), cacc=float(ca),
                        knn1=float(kn), coh=cr,
                        dual_cov=float(dual.mean()), dual_acc=float(da))
        print(f"  {tag:<16}{a*100:>8.1f}%{b*100:>8.1f}%{f:>8.3f}"
              f"{cov*100:>8.1f}%{ca*100:>8.1f}%{kn*100:>7.1f}%{cr*100:>8.1f}%"
              f"{da*100:>9.1f}%")

    _, pr_va, _ = eval_probs(net, X, y, va_idx, dev, T=T, tta=True, room=0)
    va_f1 = f1_score(y[va_idx], pr_va.argmax(1), average="macro",
                     labels=sorted(set(y[va_idx].tolist())), zero_division=0)
    print(f"  验证集宏F1（部署口径）= {va_f1:.3f}")

    # ---- 生命体征 DSP 自检（合成 0.25 Hz 呼吸 + 1.2 Hz 心跳调幅）----
    t = np.arange(200) / 50.0
    sig = 6.5 + 0.2 * np.sin(2 * np.pi * 0.25 * t) \
        + 0.05 * np.sin(2 * np.pi * 1.2 * t)
    win = np.tile(sig[:, None], (1, 64)).astype(np.float32) \
        + np.random.default_rng(seed).normal(0, 0.02, (200, 64)).astype(np.float32)
    print(f"  生命体征自检（合成 15 BPM 呼吸 / 72 BPM 心跳）: "
          f"呼吸={breathing_bpm(win):.1f} BPM  心率={heart_rate_bpm(win):.1f} BPM  "
          f"相干门={coherence_score(win)['accept']}")

    torch.save({"state": net.state_dict(), "temperature": T, "tau": tau,
                "win": WIN, "n_sub": N_SUB, "arch": "riseednet",
                "seed": seed, "va_f1": va_f1, "results": res},
               f"raw/{OUT}_seed{seed}.pth")
    return net, T, tau, cen, va_f1, res


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备: {dev}" + (f" ({torch.cuda.get_device_name(0)})"
                            if dev == "cuda" else ""))
    t0 = time.time()
    print("=" * 80)
    print("RuSeedNet —— RuView 优点 × SeedNet 底座（三种子）")
    print("=" * 80)

    X, y, d = load_all(verbose=False)
    wf = load_wifall()
    if wf is not None:
        Xw, yw = wf
        X = np.concatenate([X, Xw])
        y = np.concatenate([y, yw])
        d = np.concatenate([d, np.full(len(yw), WF_DOM, np.int64)])
    y = y.astype(np.int64)
    print(f"  数据 {X.shape}  {len(set(y.tolist()))} 类  "
          f"{len(set(d.tolist()))} 域")

    yco = get_coarse(y)
    i_p1 = np.where(d == 0)[0]
    perm = np.random.default_rng(0).permutation(len(i_p1))
    va_idx = i_p1[perm[:int(len(i_p1) * 0.15)]]

    best = None
    for seed in SEEDS:
        net, T, tau, cen, va_f1, res = run_seed(seed, X, y, yco, d,
                                                va_idx, dev)
        acc3 = np.mean([res["P1"]["acc"], res["P2"]["acc"],
                        res["3DO-d3"]["acc"]]) * 100
        print(f"  ▶ 种子 {seed}: 三集平均(P1部署口径) {acc3:.1f}%  "
              f"va宏F1 {va_f1:.3f}")
        if best is None or va_f1 > best[1]:
            best = (seed, va_f1, net, T, tau, cen, res)

    seed, va_f1, net, T, tau, cen, res = best
    torch.save({"state": net.state_dict(), "temperature": T, "tau": tau,
                "win": WIN, "n_sub": N_SUB, "arch": "riseednet",
                "seed": seed, "va_f1": va_f1, "results": res},
               f"raw/{OUT}_final.pth")
    print("\n" + "=" * 80)
    print(f"✅ 最优 RuSeedNet → raw/{OUT}_final.pth（seed={seed}, "
          f"T={T:.2f}, τ={tau:.3f}）")
    print(f"总用时 {(time.time()-t0)/60:.1f} 分钟")
    print("基准：super2n / SeedNet / cnn_v3 的旧协议成绩已作废，见 clean_protocol.py 修正协议结果")
    print("=" * 80)


if __name__ == "__main__":
    main()
