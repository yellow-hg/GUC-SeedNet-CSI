# -*- coding: utf-8 -*-
r"""
3DO 数据集验证 —— 检验守望-Net 的实现是否正确

目的：
    复现 WiFlexFormer 论文的协议（Day1 训练 → Day1/Day3 测试），
    看我们能不能达到论文的 98.41%（同域）/ 86.98%（跨域 Day3）。

    如果能达到，说明：
      ✓ 模型实现正确
      ✓ 方法本身有效
      → 我们的 P1→P2 只有 15.5%，纯粹是因为【域偏移太大】（天线高度变 35cm）

    如果达不到，说明实现有问题，需要先修。

用法: python validate_3do.py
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
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from deep_model import ShouWangNet, csibench_norm

CACHE = r"F:\newwork\refs\3do_cache.npz"
DS = 4          # 时间降采样倍数（400 → 100）


class ThreeDO(Dataset):
    """3DO 数据集包装（保留备用）"""
    def __init__(self, amp, act, mask, ds=DS):
        self.amp = amp[mask][:, ::ds]
        self.act = act[mask]
        self.window = self.amp.shape[1]

    def __len__(self):
        return len(self.act)

    def __getitem__(self, i):
        x = csibench_norm(self.amp[i])
        t = torch.from_numpy(x.astype(np.float32))
        t = t.unsqueeze(0).permute(0, 2, 1)
        return t, int(self.act[i]), 0, int(self.act[i])


def make_ds(amp, act, mask, ds=DS):
    class D(Dataset):
        def __init__(self):
            self.amp = amp[mask][:, ::ds]
            self.act = act[mask]
            self.window = self.amp.shape[1]

        def __len__(self):
            return len(self.act)

        def __getitem__(self, i):
            x = csibench_norm(self.amp[i])
            t = torch.from_numpy(x.astype(np.float32))
            t = t.unsqueeze(0).permute(0, 2, 1)
            return t, int(self.act[i]), 0, int(self.act[i])
    return D()


def train_eval(tr_ds, te_ds, n_sub, window, n_cls, epochs=8, device="cpu"):
    net = ShouWangNet(n_sub=n_sub, window=window,
                      n_act=n_cls, n_loc=1, n_pres=n_cls).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    dl = DataLoader(tr_ds, batch_size=32, shuffle=True, num_workers=0)
    ce = nn.CrossEntropyLoss()
    n_par = sum(p.numel() for p in net.parameters())
    print(f"    参数量 {n_par:,}   输入 [{n_sub}, {window}]")

    for ep in range(epochs):
        net.train()
        tot, n = 0.0, 0
        for x, a, _, _ in dl:
            x, a = x.to(device), a.to(device)
            out = net(x)
            loss = ce(out["act"], a) + 0.3 * ce(out["pres"], a)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            tot += loss.item() * x.size(0)
            n += x.size(0)
        sched.step()
        print(f"      ep{ep+1}/{epochs} loss={tot/max(n,1):.4f}")

    def ev(ds):
        net.eval()
        yt, yp = [], []
        with torch.no_grad():
            for x, a, _, _ in DataLoader(ds, batch_size=64, shuffle=False):
                yp.append(net(x.to(device))["act"].argmax(1).cpu().numpy())
                yt.append(a.numpy())
        return np.concatenate(yt), np.concatenate(yp)

    return ev


def main():
    np.random.seed(0)
    torch.manual_seed(0)
    torch.set_num_threads(14)
    dev = "cpu"

    print("=" * 74)
    print("3DO 数据集验证（检验实现是否正确）")
    print("=" * 74)

    if not os.path.exists(CACHE):
        print(f"缺少 {CACHE}，请先跑 convert_3do.py")
        return

    z = np.load(CACHE, allow_pickle=True)
    amp = z["amp"]          # [N, 400, 52]
    act = z["act"]          # 0=walk 1=lie 2=sit
    day = z["day"]          # 0=d1 1=d2 2=d3
    names = list(z["act_names"])
    print(f"数据: {amp.shape}  类别 {names}")
    print(f"幅度范围 {amp.min():.2f} ~ {amp.max():.2f}")

    # 与论文对齐：Day1 训练，Day1 / Day3 测试
    m1 = day == 0
    m3 = day == 2
    print(f"\nDay1 {m1.sum()} 窗口 / Day3 {m3.sum()} 窗口")

    # Day1 内切 80/20
    idx = np.random.permutation(m1.sum())
    cut = int(len(idx) * 0.8)
    m_tr = m1.copy()
    m_va = np.zeros_like(m1)
    pos = np.where(m1)[0]
    m_tr[pos[idx[cut:]]] = False
    m_va[pos[idx[:cut]]] = True
    # 简化：把 m1 前 80% 作训练，后 20% 作 Day1 测试
    idx1 = np.where(m1)[0]
    n_tr = int(len(idx1) * 0.8)
    m_tr = np.zeros_like(m1); m_tr[idx1[:n_tr]] = True
    m_te1 = np.zeros_like(m1); m_te1[idx1[n_tr:]] = True

    tr_ds = make_ds(amp, act, m_tr)
    te1_ds = make_ds(amp, act, m_te1)
    te3_ds = make_ds(amp, act, m3)

    print(f"\n训练 {len(tr_ds)} / Day1测试 {len(te1_ds)} / Day3测试 {len(te3_ds)}")
    print(f"窗口长度 {tr_ds.window}（原始 400，降采样 {DS}×）")

    print("\n" + "-" * 74)
    print("训练中…")
    print("-" * 74)
    t0 = time.time()
    ev = train_eval(tr_ds, te1_ds, n_sub=52, window=tr_ds.window,
                    n_cls=3, epochs=8, device=dev)
    print(f"    耗时 {time.time()-t0:.0f}s")

    print("\n" + "=" * 74)
    print("结果对比")
    print("=" * 74)
    for tag, ds in [("Day1 同域", te1_ds), ("Day3 跨域(挪家具)", te3_ds)]:
        yt, yp = ev(ds)
        a = accuracy_score(yt, yp)
        b = balanced_accuracy_score(yt, yp)
        f1 = f1_score(yt, yp, average="macro", zero_division=0)
        print(f"  {tag:<20} acc={a*100:5.1f}%  平衡={b*100:5.1f}%  "
              f"macroF1={f1:.3f}")

    print("\n  论文 WiFlexFormer 参考值：")
    print("    Day1 同域      98.41%")
    print("    Day3 跨域      86.98%")
    print("\n  若我们 Day3 也在 80% 以上 → 实现正确，")
    print("  说明 P1→P2 只有 15.5% 是【域偏移太大】而非实现问题。")
    print("=" * 74)


if __name__ == "__main__":
    main()
