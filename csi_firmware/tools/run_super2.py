# -*- coding: utf-8 -*-
r"""
守望 · super2 —— cnn_v3 完整配方 + WiFall，三种子选优

与 run_super.py（残血版）的区别：
    · 补回 coarse 0.3×CE（粗粒度 静止/运动/跌倒风险）
    · 补回 DANN 域对抗 0.2×CE（GRL 梯度反转，alpha 渐变）
    · pres 权重改为 0.3（与 cnn_v3 一致，run_super 也是 0.3）
    · 两阶段：S1 全数据 8 轮 lr2e-3（Focal）→ S2 P1+回放 5 轮 lr3e-4（CE）
    · 温度校准 fit_T（不再固定 0.7）
    · WiFall 域 id 12（n_domain=13），DANN 才能吃到这个域
    · 三种子 0/17/42，验证集(P1 15%)宏F1 选优 → raw/super2_final.pth

用法:  python run_super2.py
"""
import sys, os, time
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import warnings; warnings.filterwarnings("ignore")
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from collections import Counter

from unified_dataset import load_all, csibench_norm, N_CLASS, WIN, N_SUB
from cnn_model import CSICNN, CSIMAE
from shouwangnet_v4 import COARSE_MAP, N_COARSE

WF_PATH = r"F:\newwork\refs\wifall_cache.npz"
WF_DOM = 12          # WiFall 新域 id
SEEDS = [7, 21, 99, 123, 777]
WF_DOWN = 1.0        # 种子狩猎：WiFall 全量权重
NO_WF = "--no-wf" in sys.argv          # 无 WiFall 对照组（super2n）
OUT = "super2n" if NO_WF else "super2wh"
N_DOM = 12 if NO_WF else 13

def set_seed(s):
    np.random.seed(s)
    torch.manual_seed(s)

def load_wifall():
    if not os.path.exists(WF_PATH):
        print("  ⚠ WiFall 缓存不存在，跳过")
        return None
    z = np.load(WF_PATH, allow_pickle=True)
    X = z["X"].astype(np.float32)
    act = z["act"]
    print(f"  WiFall {X.shape}  动作分布 {dict(Counter(act.tolist()))}")
    return X, act

# ---------- 数据集（train_cnn.py 三元组版） ----------
class DS(Dataset):
    def __init__(self, X, y, d, augment=False):
        self.X, self.y, self.d = X, y, d
        self.augment = augment
    def __len__(self):
        return len(self.y)
    def __getitem__(self, i):
        x = csibench_norm(self.X[i].astype(np.float32))
        return (torch.from_numpy(x).unsqueeze(0).permute(0, 2, 1),
                int(self.y[i]), int(self.d[i]))

class MAEDS(Dataset):
    def __init__(self, X):
        self.X = X
    def __len__(self):
        return len(self.X)
    def __getitem__(self, i):
        x = self.X[i].copy()
        full = csibench_norm(x.astype(np.float32))
        xm = full.copy()
        T, K = xm.shape
        n_t = max(1, int(T * 0.4))
        s = np.random.randint(0, max(1, T - n_t))
        xm[s:s + n_t, :] = 0.0
        n_k = max(1, int(K * 0.3))
        ks = np.random.choice(K, n_k, replace=False)
        xm[:, ks] = 0.0
        return (torch.from_numpy(xm).unsqueeze(0).permute(0, 2, 1),
                torch.from_numpy(full).unsqueeze(0).permute(0, 2, 1))

def batch_augment(x):
    """批级增强（cnn_v3 原版）"""
    B, C, K, T = x.shape
    if np.random.rand() < 0.5:
        w = max(2, int(T * 0.08))
        s = np.random.randint(0, max(1, T - w))
        x[:, :, :, s:s + w] = 0.0
    if np.random.rand() < 0.3:
        for _ in range(2):
            k = np.random.randint(0, K)
            x[:, :, k, :] = 0.0
    if np.random.rand() < 0.5:
        amp = x.abs().max().item() + 1e-6
        x = x + torch.randn_like(x) * 0.02 * amp
    return x

def balanced_sampler(y, dom=None, wf_down=1.0):
    cls, cnt = np.unique(y, return_counts=True)
    w = 1.0 / cnt.astype(np.float64)
    w = w / w.sum() * len(cls)
    m = {int(c): w[i] for i, c in enumerate(cls)}
    weights = torch.tensor([m[int(c)] for c in y], dtype=torch.double)
    if dom is not None and wf_down != 1.0:
        mask = torch.from_numpy(np.asarray(dom) == WF_DOM)
        weights = weights * torch.where(mask, torch.tensor(wf_down,
                                                        dtype=torch.double),
                                        torch.tensor(1.0, dtype=torch.double))
    return WeightedRandomSampler(weights, num_samples=len(y),
                                 replacement=True)

def class_alphas(y, n_cls=N_CLASS):
    cnt = np.bincount(y, minlength=n_cls).astype(np.float64)
    cnt[cnt == 0] = 1
    return torch.tensor(np.clip((cnt.sum() / cnt) / n_cls, 0.5, 3.0),
                        dtype=torch.float32)

def get_coarse(y):
    return np.array([COARSE_MAP[int(c)] for c in y], dtype=np.int64)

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

# ---------- Stage 0: 自监督 ----------
def pretrain_mae(X, epochs, bs, dev):
    print("\n  [MAE 预训练]")
    ds = MAEDS(X)
    dl = DataLoader(ds, batch_size=bs, shuffle=True,
                    num_workers=0, drop_last=True)
    model = CSIMAE(n_sub=N_SUB, window=WIN).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    for ep in range(epochs):
        model.train()
        tot, n = 0.0, 0
        t0 = time.time()
        for xm, full in dl:
            xm, full = xm.to(dev), full.to(dev)
            rec = model(xm)
            rec_kt = rec.permute(0, 1, 3, 2)
            loss = F.mse_loss(rec_kt, full)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item() * xm.size(0)
            n += xm.size(0)
        print(f"    ep{ep+1}/{epochs} 重建MSE={tot/max(n,1):.6f} ({time.time()-t0:.0f}s)")
    return model.encoder.state_dict()

# ---------- Stage 1/2: 有监督（cnn_v3 完整损失） ----------
def train_sup(net, tr_idx, X, y, yco, d, epochs, bs, lr, dev, tag,
              use_focal=True, alpha=None, dann=True, augment=True,
              wf_down=1.0):
    ds = DS(X[tr_idx], y[tr_idx], d[tr_idx], augment=augment)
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

# ---------- 评估 ----------
def eval_idx(net, X, y, d, idx, dev, T=1.0, bs=64, tta=False):
    net.eval()
    ds = DS(X[idx], y[idx], d[idx], augment=False)
    dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0)
    yt, pr = [], []
    with torch.no_grad():
        for x, a, _ in dl:
            xs = [x]
            if tta:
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

def eval_sets(net, X, y, d, sets, T, dev):
    res = {}
    print(f"  {'数据集':<14}{'acc':>9}{'平衡':>9}{'F1':>8}{'覆盖@.6':>10}{'内acc':>9}")
    print("  " + "-" * 60)
    for tag, idx in sets:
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
        res[tag] = dict(acc=a, bal=b, f1=f, cov=c, cacc=ca)
        print(f"  {tag:<14}{a*100:>8.1f}%{b*100:>8.1f}%{f:>8.3f}"
              f"{c*100:>9.1f}%{ca*100:>8.1f}%")
    return res

# ---------- 单种子完整流程 ----------
def run_seed(seed, X, y, yco, d, va_idx, dev):
    print("\n" + "=" * 80)
    print(f"◆ 种子 {seed}")
    print("=" * 80)
    set_seed(seed)
    torch.set_num_threads(14)
    t0 = time.time()

    net = CSICNN(n_sub=N_SUB, window=WIN, n_class=N_CLASS,
                 n_coarse=N_COARSE, n_domain=N_DOM).to(dev)
    print(f"  参数量 {net.n_params():,}")

    enc = pretrain_mae(X, 2, 32, dev)
    cur = net.state_dict()
    filt = {k: v for k, v in enc.items()
            if k in cur and tuple(v.shape) == tuple(cur[k].shape)}
    net.load_state_dict(filt, strict=False)
    print(f"  自监督迁移 {len(filt)} 组")

    alpha = class_alphas(y).to(dev)
    tr = np.setdiff1d(np.arange(len(y)), va_idx)
    net = train_sup(net, tr, X, y, yco, d, 8, 32, 2e-3, dev,
                    "S1", use_focal=True, alpha=alpha, dann=True,
                    wf_down=WF_DOWN)

    # S2：P1 精调（P1 − va）+ 35% 非 P1 回放（cnn_v3 原版定义）
    i_p1 = np.where(d == 0)[0]
    p1_tr = np.setdiff1d(i_p1, va_idx)
    other = np.setdiff1d(np.arange(len(y)), i_p1)
    n_rep = int(len(other) * 0.35)
    rng2 = np.random.default_rng(seed + 1)
    rep = rng2.choice(other, size=n_rep, replace=False)
    s2 = np.concatenate([p1_tr, rep])
    print(f"  S2 精调集 P1 {len(p1_tr)} + 回放 {len(rep)} = {len(s2)}")
    net = train_sup(net, s2, X, y, yco, d, 5, 32, 3e-4, dev,
                    "S2", use_focal=False, dann=True, wf_down=WF_DOWN)

    T = fit_T(net, X, y, d, va_idx, dev)
    print(f"  温度校准 T={T:.2f}  总用时 {(time.time()-t0)/60:.1f} 分钟")

    i_p2 = np.where(d == 1)[0]
    i_d3 = np.where(d == 4)[0]
    i_wf = np.where(d == WF_DOM)[0]
    sets = (("P1", np.where(d == 0)[0]), ("P2", i_p2),
            ("3DO-d3", i_d3), ("WiFall", i_wf))
    res = eval_sets(net, X, y, d, sets, T, dev)

    yt, prob = eval_idx(net, X, y, d, va_idx, dev, T, tta=True)
    present = sorted(set(yt.tolist()))
    va_f1 = f1_score(yt, prob.argmax(1), average="macro",
                     labels=present, zero_division=0)
    print(f"  验证集宏F1 = {va_f1:.3f}")

    torch.save({"state": net.state_dict(), "temperature": T,
                "win": WIN, "n_sub": N_SUB, "arch": "cnn",
                "seed": seed, "va_f1": va_f1, "results": res,
                "wf_down": WF_DOWN, "no_wf": NO_WF},
               f"raw/{OUT}_seed{seed}.pth")
    return net, T, va_f1, res


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备: {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev == "cuda" else ""))
    t0 = time.time()
    print("=" * 80)
    if NO_WF:
        print("守望 super2n —— cnn_v3 配方对照组（无 WiFall，三种子）")
    else:
        print(f"守望 {OUT} —— WiFall 全量 + 种子狩猎 {SEEDS}")
    print("=" * 80)

    X, y, d = load_all(verbose=False)
    print(f"  基础数据 {X.shape}")
    wf = None if NO_WF else load_wifall()
    if wf is not None:
        Xw, yw = wf
        X = np.concatenate([X, Xw])
        y = np.concatenate([y, yw])
        d = np.concatenate([d, np.full(len(yw), WF_DOM, np.int64)])
    y = y.astype(np.int64)
    print(f"  总计 {X.shape}  {len(set(y.tolist()))} 类  {len(set(d.tolist()))} 域")

    yco = get_coarse(y)
    i_p1 = np.where(d == 0)[0]
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(i_p1))
    n_va = int(len(i_p1) * 0.15)
    va_idx = i_p1[perm[:n_va]]   # 验证/校准集（跨种子固定）

    best = None
    for seed in SEEDS:
        net, T, va_f1, res = run_seed(seed, X, y, yco, d, va_idx, dev)
        acc3 = np.mean([res[k]["acc"] for k in ("P1", "P2", "3DO-d3")
                        if k in res]) * 100
        print(f"  ▶ 种子 {seed}: 三集平均 {acc3:.1f}%  验证宏F1 {va_f1:.3f}")
        if best is None or va_f1 > best[1]:
            best = (seed, va_f1, net, T, res)

    seed, va_f1, net, T, res = best
    torch.save({"state": net.state_dict(), "temperature": T,
                "win": WIN, "n_sub": N_SUB, "arch": "cnn",
                "seed": seed, "va_f1": va_f1, "results": res,
                "wf_down": WF_DOWN, "no_wf": NO_WF},
               f"raw/{OUT}_final.pth")

    print("\n" + "=" * 80)
    print(f"三种子汇总（验证宏F1 选优 → seed {seed}）")
    print("=" * 80)
    print(f"✅ 最优模型已保存 → raw/{OUT}_final.pth（seed={seed}, T={T:.2f}）")
    print(f"总用时 {(time.time()-t0)/60:.1f} 分钟")
    print("对比基准 cnn_v3（旧协议口径，已被 clean_protocol.py 判定为训练集精度并作废）")
    print("=" * 80)


if __name__ == "__main__":
    main()
