# -*- coding: utf-8 -*-
r"""
房间适配器专训实验 —— 自主学习最后一块拼图

部署故事：模型带着通用能力到达新房间 → 用本地校准数据只训练
RoomLoRA 适配器（约 1,280 参数，骨干全冻结）→ 本房间精度提升，
其他房间/数据集零影响（结构性防遗忘，不依赖 EWC 超参）。

流程：
  1. 加载全能王 seednet_final（通用能力已冻结）
  2. 基线评估：P1（room=None / room=0 未训练）+ P2/3DO/WiFall
  3. 校准：仅 lora.* 参数，P1 训练子集，CE 损失，lr 1e-2 × 20 轮
  4. 复评：P1（room=0）提升量 + P2/3DO/WiFall 零变化证明

用法：F:\newwork\.venv-gpu\Scripts\python.exe adapter_calibrate.py
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from run_super2 import DS, load_wifall, WF_DOM, set_seed
from unified_dataset import load_all, N_CLASS, WIN, N_SUB
from train_seednet import eval_probs
from seed_core_shim import load_any

CHAMP = os.path.join("raw", "seednet_final.pth")


@torch.no_grad()
def quick_eval(net, X, y, idx, dev, room=None, T=1.0, bs=64):
    net.eval()
    ds = DS(X[idx], y[idx], np.zeros(len(idx), np.int64))
    dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0)
    yt, pr = [], []
    for x, a, _ in dl:
        xs = [x, torch.flip(x, dims=[3])]
        ps = [torch.softmax(net(xi.to(dev), room=room)["act"] / T, 1)
              .cpu().numpy() for xi in xs]
        pr.append(np.mean(ps, axis=0)); yt.append(a.numpy())
    yt = np.concatenate(yt); pr = np.concatenate(pr)
    yp = pr.argmax(1)
    present = sorted(set(yt.tolist()))
    return dict(acc=accuracy_score(yt, yp) * 100,
                bal=balanced_accuracy_score(yt, yp) * 100,
                f1=f1_score(yt, yp, average="macro", labels=present,
                            zero_division=0) * 100)


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(0)
    torch.set_num_threads(8)
    print(f"设备: {dev}")
    print("=" * 76)
    print("RoomLoRA 房间适配器专训（冻结骨干 · 每房间校准 · 零遗忘验证）")
    print("=" * 76)

    net, T = load_any(CHAMP, dev)
    print(f"  基座: seednet_final  arch={net.arch}  T={T:.2f}")

    X, y, d = load_all(verbose=False)
    wf = load_wifall()
    if wf is not None:
        Xw, yw = wf
        X = np.concatenate([X, Xw]); y = np.concatenate([y, yw])
        d = np.concatenate([d, np.full(len(yw), WF_DOM, np.int64)])
    y = y.astype(np.int64)

    i_p1 = np.where(d == 0)[0]
    i_p2 = np.where(d == 1)[0]
    i_d3 = np.where(d == 4)[0]
    i_wf = np.where(d == WF_DOM)[0]
    perm = np.random.default_rng(0).permutation(len(i_p1))
    va_idx = i_p1[perm[:int(len(i_p1) * 0.15)]]
    p1_tr = np.setdiff1d(i_p1, va_idx)          # 本房间校准数据（1147 窗）

    # ---- 冻结：只留 lora.* 可训练（含 net.lora. 双注册引用）----
    n_frozen = 0
    for n, p in net.named_parameters():
        if n.startswith("lora.") or n.startswith("net.lora."):
            p.requires_grad = True
        else:
            p.requires_grad = False
            n_frozen += p.numel()
    lora_n = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"  冻结骨干 {n_frozen:,} 参数；可训练适配器 {lora_n:,} 参数")

    # ---- 基线 ----
    base_p1 = quick_eval(net, X, y, i_p1, dev, room=None)
    base_p1_ad = quick_eval(net, X, y, i_p1, dev, room=0)
    base_p2 = quick_eval(net, X, y, i_p2, dev)
    base_d3 = quick_eval(net, X, y, i_d3, dev)
    base_wf = quick_eval(net, X, y, i_wf, dev)
    print(f"\n  [基线] P1={base_p1['acc']:.1f}% (adapter未训练={base_p1_ad['acc']:.1f}%)"
          f"  P2={base_p2['acc']:.1f}%  3DO={base_d3['acc']:.1f}%  "
          f"WiFall={base_wf['acc']:.1f}%")

    # ---- 校准：只训适配器 ----
    ds = DS(X[p1_tr], y[p1_tr], np.zeros(len(p1_tr), np.int64))
    dl = DataLoader(ds, batch_size=32, shuffle=True, num_workers=0,
                    drop_last=True)
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],
                            lr=1e-2, weight_decay=0.0)
    ce = nn.CrossEntropyLoss(label_smoothing=0.05)
    epochs = 20
    t0 = time.time()
    bn_layers = [m for m in net.modules() if isinstance(m, nn.BatchNorm2d)]
    for ep in range(epochs):
        net.train()
        for m in bn_layers:              # 🔑 BN 统计必须冻结：
            m.eval()                     # 单房间数据会污染全局 running stats
        tot, n = 0.0, 0
        for x, a, _ in dl:
            x, a = x.to(dev), a.to(dev)
            out = net(x, room=0)
            loss = ce(out["act"], a)
            opt.zero_grad(); loss.backward()
            opt.step()
            tot += loss.item() * x.size(0); n += x.size(0)
        if (ep + 1) % 5 == 0 or ep == 0:
            print(f"  [CAL] ep{ep+1}/{epochs} ce={tot/max(n,1):.4f} "
                  f"({time.time()-t0:.0f}s)")

    # ---- 复评 ----
    print("\n  [校准后复评]")
    post_p1 = quick_eval(net, X, y, i_p1, dev, room=0)
    post_p1_base = quick_eval(net, X, y, i_p1, dev, room=None)
    post_p2 = quick_eval(net, X, y, i_p2, dev)
    post_d3 = quick_eval(net, X, y, i_d3, dev)
    post_wf = quick_eval(net, X, y, i_wf, dev)
    post_va = quick_eval(net, X, y, va_idx, dev, room=0)

    pre = dict(P1=base_p1["acc"], P1_ad=base_p1_ad["acc"], P2=base_p2["acc"],
               D3=base_d3["acc"], WF=base_wf["acc"])
    post = dict(P1=post_p1["acc"], P1_ad=post_p1["acc"], P2=post_p2["acc"],
                D3=post_d3["acc"], WF=post_wf["acc"],
                VA=post_va["acc"])
    print(f"  {'集合':<10}{'校准前':>10}{'校准后':>10}{'变化':>9}")
    print("  " + "-" * 42)
    for k in ("P1", "P1_ad", "P2", "D3", "WF"):
        mark = "（通用集，应零变化）" if k in ("P2", "D3", "WF") else ""
        print(f"  {k:<10}{pre[k]:>9.1f}%{post[k]:>9.1f}%"
              f"{post[k]-pre[k]:>+8.1f}  {mark}")

    # ---- 保存适配器 ----
    lora_sd = {k: v for k, v in net.state_dict().items()
               if k.startswith("lora.")}
    torch.save({"lora": lora_sd, "room": 0, "base_model": CHAMP,
                "p1_before": pre["P1"], "p1_after": post["P1"],
                "epochs": epochs, "lora_params": lora_n},
               os.path.join("raw", "seednet_adapter_room0.pth"))
    print(f"\n✅ 房间适配器已保存 → raw/seednet_adapter_room0.pth"
          f"（{lora_n:,} 参数）")
    print(f"  零遗忘检验：P2/3DO/WiFall 变化 "
          f"{abs(post['P2']-pre['P2']):.2f}/"
          f"{abs(post['D3']-pre['D3']):.2f}/"
          f"{abs(post['WF']-pre['WF']):.2f} 点（应为 0.00）")
    print("=" * 76)


if __name__ == "__main__":
    main()
