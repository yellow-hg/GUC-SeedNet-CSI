# -*- coding: utf-8 -*-
r"""
SeedNet 消融实验：验证多任务各头贡献（回应审稿人"消融完整"要求）

配置（单种子 0，其余与 train_seednet 完全一致）：
  full      : 全部损失（基线 = SeedNet seed0，已有成绩 77.2%）
  act_only  : 仅 Focal(act)（最小对照）
  no_domain : 去 GRL 域对抗
  no_supcon : 去对比嵌入损失

用法：F:\newwork\.venv-gpu\Scripts\python.exe ablation_seednet.py [配置名]
结果：raw/ablation_seednet_results.json（追加式）
"""
import os, sys, time, json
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
from train_seednet import eval_probs, fit_abstention

CONFIGS = {
    "act_only":  dict(coarse=False, pres=False, recon=False, dann=False, sc=False),
    "no_domain": dict(coarse=True,  pres=True,  recon=True,  dann=False, sc=True),
    "no_supcon": dict(coarse=True,  pres=True,  recon=True,  dann=True,  sc=False),
}


def run_config(name, X, y, yco, d, va_idx, dev):
    cfg = CONFIGS[name]
    set_seed(0)
    torch.set_num_threads(14)
    net = SeedNet(n_sub=N_SUB, window=WIN, n_class=N_CLASS,
                  n_coarse=3, n_domain=13).to(dev)
    enc = pretrain_mae(X, 2, 32, dev)
    load_mae_into_seednet(net, enc)

    alpha = class_alphas(y).to(dev)
    tr = np.setdiff1d(np.arange(len(y)), va_idx)
    ds = DS(X[tr], y[tr], d[tr])
    dl = DataLoader(ds, batch_size=32,
                    sampler=balanced_sampler(y[tr], dom=d[tr], wf_down=1.0),
                    num_workers=0, drop_last=True)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=2e-2)
    steps = max(1, len(dl)) * 8
    warm = int(steps * 0.1)
    fl = FocalLoss(gamma=2.0, alpha=alpha)
    ce = nn.CrossEntropyLoss(label_smoothing=0.05)
    yco_t = torch.from_numpy(yco)
    step = 0
    t0 = time.time()
    for ep in range(8):
        net.train()
        for x, a, dd in dl:
            step += 1
            if step < warm:
                cur = 2e-3 * (step + 1) / warm
            else:
                p = (step - warm) / max(1, steps - warm)
                cur = 2e-3 * 0.5 * (1 + np.cos(np.pi * p))
            for g in opt.param_groups:
                g["lr"] = cur
            ra = min(1.0, step / max(1, steps * 0.6))
            x, a, dd = x.to(dev), a.to(dev), dd.to(dev)
            x = batch_augment(x)
            co = yco_t[a.cpu()].to(dev)
            out = net(x, grl_alpha=ra)
            loss = fl(out["act"], a)
            if cfg["coarse"]:
                loss = loss + 0.3 * ce(out["coarse"], co)
            if cfg["pres"]:
                loss = loss + 0.3 * ce(out["pres"], (a != 0).long())
            if cfg["recon"] and "recon" in out:
                loss = loss + 0.1 * F.mse_loss(out["recon"],
                                               out["recon_target"])
            if cfg["sc"] and "embed" in out:
                loss = loss + 0.1 * supcon_loss(out["embed"], a)
            if cfg["dann"] and "domain" in out:
                loss = loss + 0.2 * ce(out["domain"], dd)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
        print(f"  [{name}] ep{ep+1}/8 loss≈进行中 ({time.time()-t0:.0f}s)")

    i_p1 = np.where(d == 0)[0]
    i_p2 = np.where(d == 1)[0]
    i_d3 = np.where(d == 4)[0]
    i_wf = np.where(d == WF_DOM)[0]
    yt, pr = eval_probs(net, X, y, va_idx, dev, T=1.0, tta=True)
    va_f1 = f1_score(yt, pr.argmax(1), average="macro",
                     labels=sorted(set(yt.tolist())), zero_division=0)
    res = {"config": name, "va_f1": float(va_f1)}
    for tag, idx in (("P1", i_p1), ("P2", i_p2), ("3DO-d3", i_d3),
                     ("WiFall", i_wf)):
        if len(idx) == 0:
            continue
        yt, pr = eval_probs(net, X, y, idx, dev, T=1.0, tta=True)
        yp = pr.argmax(1)
        present = sorted(set(yt.tolist()))
        res[tag] = dict(acc=float(accuracy_score(yt, yp)),
                        bal=float(balanced_accuracy_score(yt, yp)),
                        f1=float(f1_score(yt, yp, average="macro",
                                          labels=present, zero_division=0)))
    acc3 = np.mean([res[k]["acc"] for k in ("P1", "P2", "3DO-d3")]) * 100
    print(f"  ▶ {name}: 三集平均 {acc3:.1f}%  va宏F1 {va_f1:.3f}  "
          f"P1 {res['P1']['acc']*100:.1f}%  P2 {res['P2']['acc']*100:.1f}%  "
          f"WiFall {res['WiFall']['acc']*100:.1f}%")
    torch.save({"state": net.state_dict(), "config": name,
                "temperature": 1.0, "win": WIN, "n_sub": N_SUB,
                "arch": "seednet", "results": res},
               f"raw/ablation_{name}_seed0.pth")
    return res


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "act_only"
    if name not in CONFIGS:
        print("可用配置:", list(CONFIGS)); return
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备: {dev}  消融配置: {name}")
    X, y, d = load_all(verbose=False)
    wf = load_wifall()
    if wf is not None:
        Xw, yw = wf
        X = np.concatenate([X, Xw]); y = np.concatenate([y, yw])
        d = np.concatenate([d, np.full(len(yw), WF_DOM, np.int64)])
    y = y.astype(np.int64)
    yco = get_coarse(y)
    i_p1 = np.where(d == 0)[0]
    perm = np.random.default_rng(0).permutation(len(i_p1))
    va_idx = i_p1[perm[:int(len(i_p1) * 0.15)]]

    res = run_config(name, X, y, yco, d, va_idx, dev)
    path = "raw/ablation_seednet_results.json"
    data = {}
    if os.path.exists(path):
        data = json.load(open(path, encoding="utf-8"))
    data[name] = res
    data["full_baseline_seed0"] = {
        "P1": 0.706, "P2": 0.672, "3DO-d3": 0.939, "WiFall": 0.767,
        "acc3_mean": 0.772, "va_f1": 0.625,
        "note": "来自 train_seednet.py seed0 全损失基线"}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"✅ 已追加 raw/ablation_seednet_results.json")


if __name__ == "__main__":
    main()
