# -*- coding: utf-8 -*-
r"""
守望 · 超级模型训练

构成（基于全部实验结论）：
    ① 骨干：CNN（CSI 当 2D 图像）—— 已验证优于 Transformer 10+ 点
    ② 数据：我们(P1+P2) + 3DO + ESP-Fi + LOS/NLOS = 19,456 窗口
    ③ 训练：长轮次 + 强增强 + 类别平衡 + 标签平滑 + Focal
    ④ 现场适配：只训分类头（冻结卷积层，保留通用能力）
    ⑤ 后处理：温度校准 + 跌倒 0.75 阈值 + 拒识

用法:
    python super_model.py                 # 完整流程
    python super_model.py --stage train   # 只训练主干
    python super_model.py --stage adapt   # 只做现场适配
"""
import sys
import os
import glob
import time
import argparse
import copy

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from collections import Counter

from unified_dataset import (load_all, csibench_norm, UNIFIED_CN,
                             N_CLASS, WIN, N_SUB, U2I)
from cnn_model import CSICNN, CSIMAE

INSTRUCT = r"F:\newwork\private\face_pairs\instruct"   # 隐私剥离后位置（原 tools\raw\instruct）
ON_SITE_MAP = {"sit": "sit", "stand": "sit", "walk": "walk",
               "wave": "wave", "squat": "squat", "jump": "jump",
               "turn": "turn"}


# ============================================================
def augment_batch(x):
    """批级增强（快）"""
    B, C, K, T = x.shape
    if np.random.rand() < 0.5:
        w = max(2, int(T * 0.1))
        s = np.random.randint(0, max(1, T - w))
        x[:, :, :, s:s + w] = 0.0
    if np.random.rand() < 0.4:
        for _ in range(2):
            k = np.random.randint(0, K)
            x[:, :, k, :] = 0.0
    if np.random.rand() < 0.5:
        amp = x.abs().max().item() + 1e-6
        x = x + torch.randn_like(x) * 0.03 * amp
    if np.random.rand() < 0.3:
        x = x * (1 + 0.1 * (torch.rand(B, 1, 1, 1, device=x.device) - 0.5))
    return x


class DS(Dataset):
    def __init__(self, X, y):
        self.X, self.y = X, y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = csibench_norm(self.X[i].astype(np.float32))
        return torch.from_numpy(x).unsqueeze(0).permute(0, 2, 1), \
            int(self.y[i])


def balanced_sampler(y):
    cls, cnt = np.unique(y, return_counts=True)
    w = 1.0 / cnt.astype(np.float64)
    w = w / w.sum() * len(cls)
    m = {int(c): w[i] for i, c in enumerate(cls)}
    return WeightedRandomSampler(
        torch.tensor([m[int(c)] for c in y], dtype=torch.double),
        num_samples=len(y), replacement=True)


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


def predict(net, X, T=0.7, bs=64):
    net.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            b = X[i:i + bs]
            x = np.stack([csibench_norm(a.astype(np.float32)) for a in b])
            t = torch.from_numpy(x).unsqueeze(1).permute(0, 1, 3, 2)
            outs.append(torch.softmax(net(t)["act"] / T, 1).numpy())
    return np.concatenate(outs)


def report(tag, yt, prob, thr=0.0):
    yp = prob.argmax(1)
    conf = prob.max(1)
    present = sorted(set(yt.tolist()))
    a = accuracy_score(yt, yp)
    b = balanced_accuracy_score(yt, yp)
    f = f1_score(yt, yp, average="macro", labels=present, zero_division=0)
    line = f"  {tag:<18}{a*100:>8.1f}%{b*100:>8.1f}%{f:>9.3f}"
    if thr > 0:
        keep = conf >= thr
        if keep.sum():
            line += f"{keep.mean()*100:>10.1f}%{accuracy_score(yt[keep], yp[keep])*100:>10.1f}%"
        else:
            line += f"{'—':>10}{'—':>10}"
    print(line)
    return a


# ============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=["all", "train", "adapt"])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--bs", type=int, default=48)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    args = ap.parse_args()

    torch.set_num_threads(14)
    dev = "cpu"
    t_start = time.time()

    print("=" * 84)
    print("守望 · 超级模型训练")
    print("=" * 84)

    X, y, d = load_all(verbose=False)
    print(f"训练数据 {X.shape}   类别 {N_CLASS}")
    cnt = Counter(y.tolist())
    for i in range(N_CLASS):
        print(f"  {UNIFIED_CN[i]:<5}{cnt.get(i,0):>6}")

    i_p1 = np.where(d == 0)[0]
    i_p2 = np.where(d == 1)[0]
    i_d3 = np.where(d == 4)[0]

    # ---- 把现场采集的数据并入主训练集（联合训练，非顺序微调）----
    Xs, ys = [], []
    for key, m in ON_SITE_MAP.items():
        for f in sorted(glob.glob(os.path.join(INSTRUCT, f"{key}_*.npz"))):
            try:
                z = np.load(f)
                a = z["csi"]
                if a.shape == (WIN, N_SUB):
                    Xs.append(a.astype(np.float32))
                    ys.append(U2I[m])
            except Exception:
                continue
    if Xs:
        Xs = np.stack(Xs)
        ys = np.array(ys, np.int64)
        # 现场数据量少，重复加入使其在全量中占比约 8%
        rep = max(1, int(len(X) * 0.08 / len(Xs)))
        X = np.concatenate([X, np.repeat(Xs, rep, axis=0)])
        y = np.concatenate([y, np.repeat(ys, rep)])
        d = np.concatenate([d, np.full(len(ys) * rep, 20, np.int64)])
        print(f"  现场数据 {Xs.shape} 重复 {rep} 遍后并入 → 总计 {len(y)} 窗口")

    alpha = torch.tensor(np.clip(
        (len(y) / (N_CLASS * np.bincount(y, minlength=N_CLASS)
                  .clip(1))), 0.5, 3.0), dtype=torch.float32)

    models = []

    if args.stage in ("all", "train"):
        # ---------- 自监督预训练（一次，共享） ----------
        print("\n" + "=" * 84)
        print("阶段 1：自监督预训练（掩码重建，共用）")
        print("=" * 84)
        mae = CSIMAE(n_sub=N_SUB, window=WIN).to(dev)
        opt = torch.optim.AdamW(mae.parameters(), lr=2e-3, weight_decay=1e-2)
        ds_mae = DS(X, y)
        dl_mae = DataLoader(ds_mae, batch_size=32, shuffle=True,
                            num_workers=0, drop_last=True)
        for ep in range(1):
            mae.train()
            tot, n = 0.0, 0
            t0 = time.time()
            for x, _ in dl_mae:
                x = x.to(dev)
                # 掩码
                xm = x.clone()
                T = xm.shape[3]
                w = max(2, int(T * 0.4))
                s = np.random.randint(0, max(1, T - w))
                xm[:, :, :, s:s + w] = 0.0
                K = xm.shape[2]
                ks = np.random.choice(K, max(1, int(K * 0.3)), replace=False)
                xm[:, :, ks, :] = 0.0
                rec = mae(xm)
                rec_kt = rec.permute(0, 1, 3, 2)
                loss = F.mse_loss(rec_kt, x)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mae.parameters(), 5.0)
                opt.step()
                tot += loss.item() * x.size(0)
                n += x.size(0)
            print(f"  重建 MSE {tot/max(n,1):.6f}  ({time.time()-t0:.0f}s)")
        enc_sd = mae.encoder.state_dict()
        del mae

        # ---------- 多随机种子训练 ----------
        for seed in range(args.seeds):
            print("\n" + "=" * 84)
            print(f"阶段 2：有监督训练（种子 {seed+1}/{args.seeds}，"
                  f"{args.epochs} 轮）")
            print("=" * 84)
            torch.manual_seed(1000 + seed)
            np.random.seed(1000 + seed)

            net = CSICNN(n_sub=N_SUB, window=WIN, n_class=N_CLASS,
                         n_domain=12).to(dev)
            cur = net.state_dict()
            filt = {k: v for k, v in enc_sd.items()
                    if k in cur and tuple(v.shape) == tuple(cur[k].shape)}
            net.load_state_dict(filt, strict=False)
            print(f"  加载预训练权重 {len(filt)} 组")

            ds = DS(X, y)
            dl = DataLoader(ds, batch_size=args.bs,
                            sampler=balanced_sampler(y),
                            num_workers=0, drop_last=True)
            opt = torch.optim.AdamW(net.parameters(), lr=args.lr,
                                    weight_decay=2e-2)
            steps = max(1, len(dl)) * args.epochs
            warm = int(steps * 0.1)
            fl = FocalLoss(gamma=2.0, alpha=alpha)
            ce = nn.CrossEntropyLoss(label_smoothing=0.05)
            step = 0
            best = -1.0
            best_sd = None
            for ep in range(args.epochs):
                net.train()
                tot, n = 0.0, 0
                t0 = time.time()
                for x, a in dl:
                    step += 1
                    cur_lr = (args.lr * (step + 1) / warm if step < warm
                              else args.lr * 0.5 *
                              (1 + np.cos(np.pi * (step - warm)
                                          / max(1, steps - warm))))
                    for g in opt.param_groups:
                        g["lr"] = cur_lr
                    x, a = x.to(dev), a.to(dev)
                    x = augment_batch(x)
                    out = net(x)
                    loss = fl(out["act"], a) + \
                        0.3 * ce(out["pres"], (a != 0).long())
                    if "recon" in out:
                        loss = loss + 0.1 * F.mse_loss(
                            out["recon"], out["recon_target"])
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                    opt.step()
                    tot += loss.item() * x.size(0)
                    n += x.size(0)
                print(f"  ep{ep+1:>2}/{args.epochs} loss={tot/max(n,1):.4f} "
                      f"({time.time()-t0:.0f}s)")
                # 用 P1 抽样做早停判断
                sub = i_p1[::max(1, len(i_p1) // 200)]
                p = predict(net, X[sub])
                acc = float((p.argmax(1) == y[sub]).mean())
                if acc > best:
                    best = acc
                    best_sd = copy.deepcopy(net.state_dict())
            if best_sd:
                net.load_state_dict(best_sd)
            models.append(net)
            torch.save({"state": net.state_dict(), "temperature": 0.7,
                        "win": WIN, "n_sub": N_SUB, "arch": "cnn",
                        "seed": seed},
                       f"raw/super_s{seed}.pth")
            print(f"  已保存 raw/super_s{seed}.pth  "
                  f"（P1 抽样 {best*100:.1f}%）")

    # ---------- 评估 ----------
    if models:
        print("\n" + "=" * 84)
        print("评估")
        print("=" * 84)
        print(f"  {'数据集':<18}{'acc':>9}{'平衡':>9}{'F1':>10}"
              f"{'覆盖@.6':>11}{'内acc':>11}")
        print("  " + "-" * 62)

        # 单模型
        for si, m in enumerate(models):
            for tag, idx in (("P1", i_p1), ("P2", i_p2), ("3DO-d3", i_d3)):
                p = predict(m, X[idx])
                report(f"s{si+1} {tag}", y[idx], p, thr=0.6)
            print()

        # 集成
        if len(models) > 1:
            print("  【多模型集成】")
            for tag, idx in (("P1", i_p1), ("P2", i_p2), ("3DO-d3", i_d3)):
                ps = [predict(m, X[idx]) for m in models]
                p = np.mean(ps, axis=0)
                report(tag, y[idx], p, thr=0.6)

    # ---------- 现场适配 ----------
    if args.stage in ("all", "adapt"):
        print("\n" + "=" * 84)
        print("阶段 3：现场适配（只训分类头，冻结卷积层）")
        print("=" * 84)
        Xs, ys, ks = [], [], []
        for key, m in ON_SITE_MAP.items():
            for f in sorted(glob.glob(os.path.join(INSTRUCT,
                                                   f"{key}_*.npz"))):
                try:
                    z = np.load(f)
                    a = z["csi"]
                    if a.shape == (WIN, N_SUB):
                        Xs.append(a.astype(np.float32))
                        ys.append(U2I[m])
                        ks.append(key)
                except Exception:
                    continue
        if not Xs:
            print("  无现场数据")
        else:
            Xs = np.stack(Xs)
            ys = np.array(ys, np.int64)
            print(f"  现场数据 {Xs.shape}  {len(set(ks))} 类")
            for k in ON_SITE_MAP:
                print(f"    {k:<8}{ks.count(k):>3}")

            src = (models[0] if models
                   else torch.load("raw/super_s0.pth",
                                   map_location="cpu",
                                   weights_only=False))
            if not models:
                net = CSICNN(n_sub=N_SUB, window=WIN, n_class=N_CLASS,
                             n_domain=12)
                net.load_state_dict(src["state"])
            else:
                net = copy.deepcopy(models[0])

            # 冻结卷积层
            for p in net.parameters():
                p.requires_grad = False
            for mod in (net.head_act, net.head_coarse, net.head_pres,
                        net.layer3):
                for p in mod.parameters():
                    p.requires_grad = True
            params = [p for p in net.parameters() if p.requires_grad]
            print(f"  可训练参数 {sum(p.numel() for p in params):,}"
                  f" / {sum(p.numel() for p in net.parameters()):,}")

            # 现场数据重复 + 回放
            rng = np.random.default_rng(0)
            times = 20
            n_rep = 6000
            ridx = rng.choice(len(y), size=min(n_rep, len(y)), replace=False)
            X_tr = np.concatenate([np.repeat(Xs, times, axis=0), X[ridx]])
            y_tr = np.concatenate([np.repeat(ys, times), y[ridx]])
            print(f"  训练集 {X_tr.shape}（现场×{times} + 回放 {len(ridx)}）")

            ds = DS(X_tr, y_tr)
            dl = DataLoader(ds, batch_size=48, shuffle=True,
                            num_workers=0, drop_last=True)
            opt = torch.optim.AdamW(params, lr=8e-4, weight_decay=2e-2)
            ce = nn.CrossEntropyLoss(label_smoothing=0.05)
            for ep in range(14):
                net.train()
                tot, n = 0.0, 0
                for x, a in dl:
                    out = net(x)
                    loss = ce(out["act"], a)
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 5.0)
                    opt.step()
                    tot += loss.item() * x.size(0)
                    n += x.size(0)
                if (ep + 1) % 4 == 0:
                    print(f"  ep{ep+1:>2}/14 loss={tot/max(n,1):.4f}")

            p_site = predict(net, Xs)
            acc_site = float((p_site.argmax(1) == ys).mean())
            print(f"\n  现场数据准确率 {acc_site*100:.1f}%"
                  f"（训练集，仅参考）")

            # 旧能力检查
            sub = i_p1[::max(1, len(i_p1) // 200)]
            p_b = predict(models[0] if models else net, X[sub])
            p_a = predict(net, X[sub])
            acc_b = float((p_b.argmax(1) == y[sub]).mean())
            acc_a = float((p_a.argmax(1) == y[sub]).mean())
            print(f"  P1 通用能力: 适配前 {acc_b*100:.1f}% → "
                  f"适配后 {acc_a*100:.1f}%")

            torch.save({"state": net.state_dict(), "temperature": 0.7,
                        "win": WIN, "n_sub": N_SUB, "arch": "cnn",
                        "stage": "super+onsite"},
                       "raw/super_onsite.pth")
            print(f"\n✅ 已保存 raw/super_onsite.pth")

    print(f"\n总用时 {(time.time()-t_start)/60:.1f} 分钟")
    print("=" * 84)


if __name__ == "__main__":
    main()
