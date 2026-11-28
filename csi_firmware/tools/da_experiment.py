# -*- coding: utf-8 -*-
r"""
域适应实验 —— 跨位置失效到底能救回多少？

对比四个方案：
  A 基线      : 只用 P1 训练 → P2 测试（零样本）
  B BN 适应   : P1 训练 → 用 P2 的【无标签】数据重算 BN 统计 → P2 测试
  C 少量微调 5% : P1 预训练 → 用 5% P2 有标签微调 → P2 剩余测试
  D 少量微调 10%: 同上，10%

判定标准：
  - B 提升了 → 说明"无标签自适应"可行，部署时只需环境数据不要标签
  - C/D 提升了 → 说明"现场采少量数据"有效，对应我们的校准流程

用法: python da_experiment.py
"""
import sys
import os
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             f1_score)

from deep_model import ShouWangNet, CSIDataset, build_samples, CLASS_CN


def set_seed(s=0):
    np.random.seed(s)
    torch.manual_seed(s)


def get_window(ds):
    d = ds
    for _ in range(5):
        if hasattr(d, "window"):
            return d.window
        if hasattr(d, "dataset"):
            d = d.dataset
            continue
        break
    return 100


def train(net, ds, epochs=6, lr=1e-3, bs=16, multi=True, device="cpu",
          verbose=True):
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    dl = DataLoader(ds, batch_size=bs, shuffle=True, num_workers=0)
    ce = nn.CrossEntropyLoss()
    for ep in range(epochs):
        net.train()
        tot, n = 0.0, 0
        for x, a, l, p in dl:
            x, a, l, p = x.to(device), a.to(device), l.to(device), p.to(device)
            out = net(x)
            loss = ce(out["act"], a)
            if multi:
                loss = loss + 0.3 * ce(out["loc"], l) + 0.3 * ce(out["pres"], p)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            tot += loss.item() * x.size(0)
            n += x.size(0)
        sched.step()
        if verbose:
            print(f"      ep{ep+1}/{epochs} loss={tot/max(n,1):.4f}")
    return net


def evaluate(net, ds, device="cpu", bs=32):
    net.eval()
    dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0)
    yt, yp = [], []
    with torch.no_grad():
        for x, a, l, p in dl:
            out = net(x.to(device))
            yp.append(out["act"].argmax(1).cpu().numpy())
            yt.append(a.numpy())
    return np.concatenate(yt), np.concatenate(yp)


def bn_adapt(net, ds, device="cpu", bs=32, passes=2):
    """
    无标签 BN 适应（TENT-lite）：
    只用目标域数据前向，让 BatchNorm 的 running_mean/var 重新统计
    """
    net.train()
    for m in net.modules():
        if isinstance(m, nn.BatchNorm1d):
            m.momentum = 0.1
            m.reset_running_stats()
    dl = DataLoader(ds, batch_size=bs, shuffle=True, num_workers=0)
    with torch.no_grad():
        for _ in range(passes):
            for x, _, _, _ in dl:
                net(x.to(device))
    return net


def report(name, yt, yp):
    a = accuracy_score(yt, yp)
    b = balanced_accuracy_score(yt, yp)
    f1 = f1_score(yt, yp, average=None, labels=range(8), zero_division=0)
    print(f"  {name:<26} acc={a*100:5.1f}%  平衡={b*100:5.1f}%  "
          f"macroF1={f1.mean():.3f}")
    return a, b, f1


def main():
    set_seed(0)
    torch.set_num_threads(14)
    dev = "cpu"

    print("=" * 76)
    print("域适应实验：跨位置失效能救回多少？")
    print("=" * 76)

    samples = build_samples(("p1", "p2"))
    s1 = [s for s in samples if s["session"] == "p1"]
    s2 = [s for s in samples if s["session"] == "p2"]
    print(f"P1 {len(s1)} 段 / P2 {len(s2)} 段")

    ds1 = CSIDataset(s1, window=100, stride=100)
    ds2 = CSIDataset(s2, window=100, stride=100)
    print(f"P1 {len(ds1)} 窗口 / P2 {len(ds2)} 窗口")

    # P2 按【段】切分成 适应集 / 测试集
    path2seg = {}
    for path, act, loc, pres, st, pad in ds2.index:
        if path not in path2seg:
            path2seg[path] = os.path.splitext(os.path.basename(path))[0]
    segs = sorted(set(path2seg.values()))
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(segs))
    n_adapt = max(1, int(len(segs) * 0.30))
    adapt_segs = set(segs[i] for i in perm[:n_adapt])
    win_adapt = [i for i in range(len(ds2.index))
                 if path2seg[ds2.index[i][0]] in adapt_segs]
    win_test = [i for i in range(len(ds2.index))
                if path2seg[ds2.index[i][0]] not in adapt_segs]
    print(f"P2 适应池 {len(adapt_segs)} 段（{len(win_adapt)} 窗口）"
          f" / 测试集 {len(segs)-len(adapt_segs)} 段（{len(win_test)} 窗口）")

    ds_adapt = Subset(ds2, win_adapt)
    ds_test = Subset(ds2, win_test)

    results = {}

    # ---------- A 基线 ----------
    print("\n" + "-" * 76)
    print("[A] 基线：只用 P1 训练（零样本迁移）")
    print("-" * 76)
    set_seed(0)
    netA = ShouWangNet(n_sub=64, window=100).to(dev)
    t0 = time.time()
    train(netA, ds1, epochs=6, device=dev)
    yt, yp = evaluate(netA, ds_test, dev)
    results["A"] = report("A 零样本 (P1→P2)", yt, yp)
    print(f"      耗时 {time.time()-t0:.0f}s")

    # ---------- B BN 适应 ----------
    print("\n" + "-" * 76)
    print("[B] BN 统计适应：用 P2 无标签数据重算 BatchNorm")
    print("-" * 76)
    netB = ShouWangNet(n_sub=64, window=100).to(dev)
    netB.load_state_dict(netA.state_dict())
    t0 = time.time()
    bn_adapt(netB, ds_adapt, dev, passes=3)
    yt, yp = evaluate(netB, ds_test, dev)
    results["B"] = report("B BN 适应 (无标签)", yt, yp)
    print(f"      耗时 {time.time()-t0:.0f}s")

    # ---------- C/D 少样本微调 ----------
    for frac, tag in [(0.10, "C"), (0.30, "D")]:
        print("\n" + "-" * 76)
        print(f"[{tag}] 少样本微调：适应池的 {int(frac*100)}% 用于微调")
        print("-" * 76)
        sub = Subset(ds_adapt, np.arange(int(len(win_adapt) * frac)))
        netX = ShouWangNet(n_sub=64, window=100).to(dev)
        netX.load_state_dict(netA.state_dict())
        t0 = time.time()
        train(netX, sub, epochs=4, lr=3e-4, device=dev)
        yt, yp = evaluate(netX, ds_test, dev)
        results[tag] = report(f"{tag} 微调 {int(frac*100)}%", yt, yp)
        print(f"      耗时 {time.time()-t0:.0f}s")

    # ---------- 汇总 ----------
    print("\n" + "=" * 76)
    print("汇总")
    print("=" * 76)
    print(f"  {'方案':<26}{'准确率':>10}{'平衡准确率':>12}{'macroF1':>10}")
    print("  " + "-" * 62)
    for k in ("A", "B", "C", "D"):
        if k not in results:
            continue
        a, b, f1 = results[k]
        print(f"  {k:<26}{a*100:>9.1f}%{b*100:>11.1f}%{f1.mean():>10.3f}")

    base = results["A"][0]
    print()
    for k in ("B", "C", "D"):
        if k in results:
            d = (results[k][0] - base) * 100
            print(f"  {k} 相对基线: {d:+.1f} 点")

    print("\n" + "=" * 76)
    print("结论")
    print("=" * 76)
    best = max(results.items(), key=lambda t: t[1][0])
    print(f"  基线(A)      : {base*100:.1f}%")
    print(f"  最佳方案     : {best[0]} → {best[1][0]*100:.1f}%")
    if best[1][0] - base >= 0.15:
        print()
        print("  => 域适应显著有效！")
        print("     说明「部署时用少量现场数据自适应」是正确产品设计。")
    elif best[1][0] - base >= 0.05:
        print()
        print("  => 域适有效果但不够，需要更多现场数据或更强方法。")
    else:
        print()
        print("  => 域适应也难救。跨位置是根本性物理限制，")
        print("     产品上应改为「每个位置单独训练模型」。")
    print("=" * 76)


if __name__ == "__main__":
    main()
