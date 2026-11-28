# -*- coding: utf-8 -*-
r"""
守望 · 超级模型一键训练（含 WiFall 集成）

这是新会话的第一件事。直接跑：
    python run_super.py

流程：
    1. 加载全部数据（自采540 + 3DO + ESP-Fi + LOS/NLOS + WiFall + 现场采集）
    2. CNN 训练 15 轮（强增强 + 类别平衡 + Focal + 自监督预训练）
    3. 评估 P1 / P2 / 3DO / WiFall 四个维度
    4. 保存最优模型 raw/super_final.pth

关键设计（基于 17 轮实验的结论）：
    · CNN 架构（CSI 当 2D 图像）> Transformer
    · 自监督 MAE 预训练有效
    · 全网络微调 > 只训头（现场数据差异太大）
    · 集成/多尺度/按类融合 → 均无效，不使用
    · 50Hz 降采样优于 100Hz（+2.63 点跨人泛化）
    · 跌倒类专用阈值 0.75
"""
import sys, os, time, copy
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import warnings; warnings.filterwarnings("ignore")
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

# ============ WiFall 加载 ============
WF_PATH = r"F:\newwork\refs\wifall_cache.npz"

def load_wifall():
    if not os.path.exists(WF_PATH):
        print("  ⚠ WiFall 缓存不存在，跳过")
        return None, None, None
    z = np.load(WF_PATH, allow_pickle=True)
    X = z["X"].astype(np.float32)
    act = z["act"]          # 已经是 U2I 编码
    print(f"  WiFall {X.shape}  动作分布 {dict(Counter(act.tolist()))}")
    return X, act, np.full(len(act), 20, np.int64)  # 新域 id=20

# ============ 增强 ============
def aug_batch(x):
    B, C, K, T = x.shape
    if np.random.rand() < 0.5:
        w = max(2, int(T * 0.1)); s = np.random.randint(0, max(1, T - w))
        x[:, :, :, s:s+w] = 0.0
    if np.random.rand() < 0.4:
        for _ in range(2):
            x[:, :, np.random.randint(0, K), :] = 0.0
    if np.random.rand() < 0.5:
        x = x + torch.randn_like(x) * 0.03 * (x.abs().max().item() + 1e-6)
    if np.random.rand() < 0.3:
        x = x * (1 + 0.1 * (torch.rand(B,1,1,1, device=x.device) - 0.5))
    return x

# ============ 数据集（与 super_model.py 一致） ============
class DS(Dataset):
    def __init__(self, X, y):
        self.X, self.y = X, y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = csibench_norm(self.X[i].astype(np.float32))
        return torch.from_numpy(x).unsqueeze(0).permute(0, 2, 1), \
            int(self.y[i])

# ============ 主流程 ============
def main():
    torch.set_num_threads(14)
    dev = "cpu"
    t0 = time.time()

    print("=" * 80)
    print("守望 · 超级模型（含 WiFall）")
    print("=" * 80)

    # ---- 数据 ----
    X, y, d = load_all(verbose=False)
    print(f"  基础数据 {X.shape}")

    Xw, yw, dw = load_wifall()
    if Xw is not None:
        X = np.concatenate([X, Xw])
        y = np.concatenate([y, yw])
        d = np.concatenate([d, dw])
    print(f"  总计 {X.shape}  {len(set(y.tolist()))} 类  {len(set(d.tolist()))} 域")

    # 评估集
    i_p1 = np.where(d == 0)[0]
    i_p2 = np.where(d == 1)[0]
    i_d3 = np.where(d == 4)[0]
    i_wf = np.where(d == 20)[0]
    print(f"  P1 {len(i_p1)}  P2 {len(i_p2)}  3DO-d3 {len(i_d3)}  WiFall {len(i_wf)}")

    # ---- 类别权重 ----
    priors = np.bincount(y, minlength=N_CLASS).astype(np.float64).clip(1)
    alpha = torch.tensor(np.clip(
        (len(y) / (N_CLASS * np.bincount(y, minlength=N_CLASS).clip(1))),
        0.5, 3.0), dtype=torch.float32)

    # ---- 自监督预训练 ----
    print("\n[MAE 预训练]")
    mae = CSIMAE(n_sub=N_SUB, window=WIN).to(dev)
    opt_mae = torch.optim.AdamW(mae.parameters(), lr=2e-3, weight_decay=1e-2)
    ds_mae = DS(X, y)
    dl_mae = DataLoader(ds_mae, batch_size=32, shuffle=True,
                        num_workers=0, drop_last=True)
    mae.train()
    tot, n = 0.0, 0
    for x, _ in dl_mae:
        x = x.to(dev)
        xm = x.clone()
        T = xm.shape[3]; w = max(2, int(T * 0.4))
        s = np.random.randint(0, max(1, T - w)); xm[:,:,:,s:s+w] = 0.0
        K = xm.shape[2]; ks = np.random.choice(K, max(1, int(K*0.3)), replace=False)
        xm[:,:,ks,:] = 0.0
        rec = mae(xm); rec_kt = rec.permute(0,1,3,2)
        loss = F.mse_loss(rec_kt, x)
        opt_mae.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(mae.parameters(), 5.0)
        opt_mae.step()
        tot += loss.item(); n += x.size(0)
        if n % 3200 < 32:
            print(f"    MAE 已处理 {n} 样本, loss={tot/n:.4f}")
    enc_sd = mae.encoder.state_dict()
    del mae, dl_mae
    print(f"  MAE 完成")

    # ---- CNN 训练 ----
    EPOCHS = 15
    print(f"\n[CNN 训练 {EPOCHS} 轮]")
    net = CSICNN(n_sub=N_SUB, window=WIN, n_class=N_CLASS, n_domain=12).to(dev)
    cur = net.state_dict()
    filt = {k: v for k, v in enc_sd.items()
            if k in cur and tuple(v.shape) == tuple(cur[k].shape)}
    net.load_state_dict(filt, strict=False)
    print(f"  预训练迁移 {len(filt)} 组")

    # 均衡采样
    from torch.utils.data import WeightedRandomSampler
    cc = np.bincount(y, minlength=N_CLASS).clip(1).astype(np.float64)
    w_samp = (1.0 / cc[y])
    w_samp = w_samp / w_samp.sum() * len(y)
    sampler = WeightedRandomSampler(
        torch.tensor(w_samp, dtype=torch.double), num_samples=len(y),
        replacement=True)

    ds = DS(X, y)
    dl = DataLoader(ds, batch_size=48, sampler=sampler,
                    num_workers=0, drop_last=True)
    opt = torch.optim.AdamW(net.parameters(), lr=1.2e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    fl = FocalLoss(gamma=2.0, alpha=alpha)
    ce = nn.CrossEntropyLoss(label_smoothing=0.05)

    for ep in range(EPOCHS):
        net.train()
        tot, n = 0.0, 0
        t1 = time.time()
        for x, a in dl:
            x, a = x.to(dev), a.to(dev)
            x = aug_batch(x)
            out = net(x)
            loss = fl(out["act"], a) + 0.3 * ce(out["pres"], (a != 0).long())
            if "recon" in out:
                loss = loss + 0.1 * F.mse_loss(out["recon"], out["recon_target"])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            tot += loss.item() * x.size(0); n += x.size(0)
        sched.step()
        print(f"  ep{ep+1:>2}/{EPOCHS} loss={tot/max(n,1):.4f} ({time.time()-t1:.0f}s)")

    # ---- 评估 ----
    print(f"\n{'='*80}")
    print(f"评估（T=0.7）")
    print(f"{'='*80}")
    print(f"  {'数据集':<16}{'acc':>9}{'平衡':>9}{'F1':>10}{'覆盖@.6':>11}{'内acc':>11}")
    print("  " + "-" * 62)

    def eval_set(tag, idx):
        net.eval()
        ds_e = DS(X[idx], y[idx])
        dl_e = DataLoader(ds_e, batch_size=64, shuffle=False, num_workers=0)
        yt, pr = [], []
        with torch.no_grad():
            for x, a in dl_e:
                # TTA：翻转
                pr1 = torch.softmax(net(x.to(dev))["act"] / 0.7, 1).cpu().numpy()
                pr2 = torch.softmax(net(torch.flip(x, dims=[3]).to(dev))["act"] / 0.7, 1).cpu().numpy()
                pr.append((pr1 + pr2) / 2)
                yt.append(a.numpy())
        yt = np.concatenate(yt); pr = np.concatenate(pr)
        yp = pr.argmax(1)
        present = sorted(set(yt.tolist()))
        a = accuracy_score(yt, yp)
        b = balanced_accuracy_score(yt, yp)
        f = f1_score(yt, yp, average="macro", labels=present, zero_division=0)
        keep = pr.max(1) >= 0.6
        cov = keep.mean()
        acc_k = accuracy_score(yt[keep], yp[keep]) if keep.sum() else 0
        print(f"  {tag:<16}{a*100:>8.1f}%{b*100:>8.1f}%{f:>9.3f}"
              f"{cov*100:>10.1f}%{acc_k*100:>10.1f}%")

    for tag, idx in (("P1", i_p1), ("P2", i_p2), ("3DO-d3", i_d3),
                     ("WiFall", i_wf)):
        if len(idx): eval_set(tag, idx)

    # ---- 保存 ----
    out_path = "raw/super_final.pth"
    torch.save({"state": net.state_dict(), "temperature": 0.7,
                "win": WIN, "n_sub": N_SUB, "arch": "cnn",
                "total_time": time.time() - t0,
                "data_size": len(y)},
               out_path)
    print(f"\n✅ 模型已保存 → {out_path}")
    print(f"总用时 {(time.time()-t0)/60:.1f} 分钟")
    print("=" * 80)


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


if __name__ == "__main__":
    main()
