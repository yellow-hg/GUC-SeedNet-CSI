# -*- coding: utf-8 -*-
r"""
正确姿势的现场微调

三种方案对比（5 折交叉验证）：
    A. 全网络微调（上次的做法，易过拟合）
    B. 只训分类头（冻结卷积层，保留通用特征）
    C. B + 旧模型集成

用法: python proper_finetune.py
"""
import sys
import os
import glob
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from collections import Counter

from unified_dataset import (load_all, csibench_norm, UNIFIED_CN,
                             N_CLASS, WIN, N_SUB, U2I)
from cnn_model import CSICNN

SRC = r"F:\newwork\private\face_pairs\instruct"   # 隐私剥离后位置（原 tools\raw\instruct）
USE = ["sit", "stand", "walk", "wave", "squat", "jump", "turn"]
LABEL_MAP = {"sit": "sit", "stand": "sit", "walk": "walk",
             "wave": "wave", "squat": "squat", "jump": "jump",
             "turn": "turn"}
BASE = "raw/cnn_v3.pth"
if not os.path.exists(BASE):
    BASE = "raw/cnn_v3_cal.pth"


def load_data():
    X, y, keys = [], [], []
    for key in USE:
        for f in sorted(glob.glob(os.path.join(SRC, f"{key}_*.npz"))):
            try:
                z = np.load(f)
                a = z["csi"]
                if a.shape == (WIN, N_SUB):
                    X.append(a.astype(np.float32))
                    y.append(U2I[LABEL_MAP[key]])
                    keys.append(key)
            except Exception:
                continue
    return np.stack(X), np.array(y, np.int64), keys


def augment(a):
    out = a.copy()
    if np.random.rand() < 0.6:
        out = np.roll(out, np.random.randint(5, 60), axis=0)
    if np.random.rand() < 0.3:
        out = np.roll(out, np.random.randint(1, 4), axis=1)
    if np.random.rand() < 0.5:
        out = out * np.random.uniform(0.9, 1.1)
    if np.random.rand() < 0.5:
        out = out + np.random.randn(*out.shape).astype(np.float32) \
            * 0.02 * out.std()
    if np.random.rand() < 0.3:
        T = out.shape[0]
        w = np.random.randint(5, 30)
        s = np.random.randint(0, T - w)
        out[s:s + w, :] = 0.0
    return out


class DS(Dataset):
    def __init__(self, X, y, aug=0):
        self.X, self.y, self.aug = X, y, aug

    def __len__(self):
        return len(self.y) * max(1, self.aug)

    def __getitem__(self, i):
        j = i % len(self.y)
        a = self.X[j]
        if self.aug > 1:
            a = augment(a)
        x = csibench_norm(a.astype(np.float32))
        return torch.from_numpy(x).unsqueeze(0).permute(0, 2, 1), \
            int(self.y[j])


def build_net():
    ck = torch.load(BASE, map_location="cpu", weights_only=False)
    sd = ck["state"]
    ncls = sd["head_act.weight"].shape[0]
    ndom = 9
    for k, v in sd.items():
        if ("domain_head" in k and k.endswith("weight")
                and v.dim() == 2 and v.shape[1] == 64):
            ndom = v.shape[0]
    net = CSICNN(n_sub=N_SUB, window=WIN, n_class=ncls, n_domain=ndom)
    net.load_state_dict(sd)
    return net


def predict(net, X, T=0.7):
    net.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(X), 64):
            b = X[i:i + 64]
            x = np.stack([csibench_norm(a.astype(np.float32)) for a in b])
            t = torch.from_numpy(x).unsqueeze(1).permute(0, 1, 3, 2)
            outs.append(torch.softmax(net(t)["act"] / T, 1).numpy())
    return np.concatenate(outs)


def freeze_backbone(net, keep_layers=1):
    """冻结所有层，只解冻最后 keep_layers 个 ResBlock + 分类头"""
    for p in net.parameters():
        p.requires_grad = False
    # 分类头
    for p in net.head_act.parameters():
        p.requires_grad = True
    for p in net.head_coarse.parameters():
        p.requires_grad = True
    for p in net.head_pres.parameters():
        p.requires_grad = True
    if hasattr(net, "domain_head"):
        for p in net.domain_head.parameters():
            p.requires_grad = True
    if hasattr(net, "recon_head"):
        for p in net.recon_head.parameters():
            p.requires_grad = True
    # 最后一个 ResBlock 组
    layers = [net.layer3, net.layer2, net.layer1]
    for blk in layers[:keep_layers]:
        for p in blk.parameters():
            p.requires_grad = True


def train_one(tr_X, tr_y, Xr, yr, mode, epochs=20, rng=None):
    net = build_net()
    if mode == "head":
        freeze_backbone(net, keep_layers=1)
    params = [p for p in net.parameters() if p.requires_grad]
    n_par = sum(p.numel() for p in params)
    lr = 8e-4 if mode == "head" else 4e-4
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    ce = nn.CrossEntropyLoss(label_smoothing=0.05)

    aug = 40 if mode == "head" else 30
    ds = DS(tr_X, tr_y, aug=aug)
    dl = DataLoader(ds, batch_size=48, shuffle=True, num_workers=0,
                    drop_last=True)
    for ep in range(epochs):
        net.train()
        for x, a in dl:
            out = net(x)
            loss = ce(out["act"], a)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
        # 回放
        bi = rng.choice(len(yr), size=256, replace=False)
        xr = np.stack([csibench_norm(Xr[j].astype(np.float32))
                       for j in bi])
        tr_t = torch.from_numpy(xr).unsqueeze(1).permute(0, 1, 3, 2)
        ar = torch.from_numpy(yr[bi])
        outr = net(tr_t)
        loss = ce(outr["act"], ar)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        opt.step()
        sched.step()
    return net, n_par


def main():
    torch.set_num_threads(14)
    rng = np.random.default_rng(0)

    print("=" * 80)
    print("正确姿势的现场微调（三种方案对比）")
    print("=" * 80)

    X, y, keys = load_data()
    print(f"现场数据 {X.shape}  基础模型 {BASE}")
    c = Counter(keys)
    for k in USE:
        print(f"  {k:<8}{c.get(k,0):>3}")

    print("\n加载回放…")
    Xr, yr, _ = load_all(verbose=False)

    # 分折
    fold_ids = np.zeros(len(y), dtype=int)
    for k in USE:
        idx = [i for i, kk in enumerate(keys) if kk == k]
        for fi, i in enumerate(idx):
            fold_ids[i] = fi

    # 旧模型（用于集成对比）
    old = build_net()

    results = {"base": [], "full": [], "head": [], "head+old": []}

    print("\n" + "=" * 80)
    print("5 折交叉验证")
    print("=" * 80)

    for fi in range(5):
        te = np.where(fold_ids == fi)[0]
        tr = np.where(fold_ids != fi)[0]
        if len(te) == 0:
            continue

        # ① 基础模型（不微调）
        p_base = predict(old, X[te])
        results["base"].append(float((p_base.argmax(1) == y[te]).mean()))

        # ② 全网络微调
        net_f, _ = train_one(X[tr], y[tr], Xr, yr, "full",
                             epochs=20, rng=rng)
        p_f = predict(net_f, X[te])
        results["full"].append(float((p_f.argmax(1) == y[te]).mean()))

        # ③ 只训分类头
        net_h, npar = train_one(X[tr], y[tr], Xr, yr, "head",
                                epochs=20, rng=rng)
        p_h = predict(net_h, X[te])
        results["head"].append(float((p_h.argmax(1) == y[te]).mean()))

        # ④ 只训头 + 旧模型集成
        p_ens = (p_h + p_base) / 2
        results["head+old"].append(
            float((p_ens.argmax(1) == y[te]).mean()))

        print(f"  折{fi+1}: base {results['base'][-1]*100:5.1f}%  "
              f"full {results['full'][-1]*100:5.1f}%  "
              f"head {results['head'][-1]*100:5.1f}%  "
              f"head+old {results['head+old'][-1]*100:5.1f}%  "
              f"（头部参数 {npar:,}）")

    print()
    print("=" * 80)
    print("汇总")
    print("=" * 80)
    print(f"  {'方案':<24}{'交叉验证准确率':>16}")
    print("  " + "-" * 42)
    names = {"base": "原始模型（不微调）",
             "full": "全网络微调（上次做法）",
             "head": "只训分类头（推荐）",
             "head+old": "只训头 + 旧模型集成"}
    best = None
    for k in ("base", "full", "head", "head+old"):
        if not results[k]:
            continue
        m = np.mean(results[k])
        print(f"  {names[k]:<24}{m*100:>15.1f}%")
        if best is None or m > best[1]:
            best = (k, m)
    print()
    print(f"  ✅ 最优方案: {names[best[0]]}  ({best[1]*100:.1f}%)")

    # 用最优方案训练最终模型
    print("\n" + "=" * 80)
    print(f"用 {names[best[0]]} 训练最终模型（全部数据）")
    print("=" * 80)
    if best[0] in ("head", "head+old"):
        net_final, _ = train_one(X, y, Xr, yr, "head", epochs=24, rng=rng)
    else:
        net_final, _ = train_one(X, y, Xr, yr, "full", epochs=24, rng=rng)

    p_tr = predict(net_final, X)
    print(f"  训练集拟合 {float((p_tr.argmax(1)==y).mean())*100:.1f}%")

    # 关键：旧模型能力是否保留
    print("\n  旧模型能力保留检查（P1 抽查 200 个窗口）：")
    import numpy as _np
    i_p1 = _np.where(_np.load(
        r"F:\newwork\refs\3do_cache.npz", allow_pickle=True)["day"] >= 0)[0] \
        if False else None
    Xall, yall, dall = load_all(verbose=False)
    ip1 = _np.where(dall == 0)[0][:200]
    p_new = predict(net_final, Xall[ip1])
    p_old = predict(old, Xall[ip1])
    acc_new = float((p_new.argmax(1) == yall[ip1]).mean())
    acc_old = float((p_old.argmax(1) == yall[ip1]).mean())
    print(f"    旧模型 P1 准确率 {acc_old*100:.1f}%")
    print(f"    新模型 P1 准确率 {acc_new*100:.1f}%  "
          f"（{'保留' if acc_new > acc_old-0.05 else '退化'}）")
    del Xall

    torch.save({"state": net_final.state_dict(), "temperature": 0.7,
                "win": WIN, "n_sub": N_SUB, "arch": "cnn",
                "mode": best[0], "cv_acc": float(best[1]),
                "ts": time.strftime("%Y-%m-%d %H:%M:%S")},
               "raw/cnn_head.pth")
    print(f"\n✅ 已保存 raw/cnn_head.pth  (CV {best[1]*100:.1f}%)")
    print("=" * 80)


if __name__ == "__main__":
    main()
