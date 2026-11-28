# -*- coding: utf-8 -*-
r"""
现场采集数据 → 交叉验证微调 → 最终模型

数据：private/face_pairs/instruct/*.npz（7 类 × 5 组，排除 empty）
      —— 原 tools/raw/instruct 的人脸+CSI 配对数据已于 2026-11-14 剥离到
      F:\newwork\private\face_pairs\instruct（见 tools\raw\README_PRIVATE.md）
方法：
    1. 5 折交叉验证（每类 5 个样本，按样本序号分折）
    2. 训练时做数据增强（时间平移、子载波平移、噪声、缩放）
    3. 混入回放数据防止遗忘
    4. 报告诚实的交叉验证准确率
    5. 全量训练最终模型

用法: python cv_finetune.py
"""
import sys
import os
import glob
import copy
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import accuracy_score, confusion_matrix

from unified_dataset import (load_all, csibench_norm, UNIFIED_CN,
                             N_CLASS, WIN, N_SUB, U2I)
from cnn_model import CSICNN

SRC = r"F:\newwork\private\face_pairs\instruct"   # 隐私剥离后位置（原 tools\raw\instruct）
USE = ["sit", "stand", "walk", "wave", "squat", "jump", "turn"]
# 「站立」在 9 类系统里没有独立类别，归入「坐着」（都是有人但静止）
LABEL_MAP = {"sit": "sit", "stand": "sit", "walk": "walk",
             "wave": "wave", "squat": "squat", "jump": "jump",
             "turn": "turn"}
BASE = "raw/cnn_onsite.pth"
if not os.path.exists(BASE):
    BASE = "raw/cnn_v3_cal.pth"


def load_data():
    X, y, keys = [], [], []
    for key in USE:
        fs = sorted(glob.glob(os.path.join(SRC, f"{key}_*.npz")))
        for f in fs:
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
    """单样本增强"""
    out = a.copy()
    r = np.random.rand()
    # 时间平移（循环）
    if r < 0.6:
        s = np.random.randint(5, 60)
        out = np.roll(out, s, axis=0)
    # 子载波平移
    if np.random.rand() < 0.3:
        k = np.random.randint(1, 4)
        out = np.roll(out, k, axis=1)
    # 幅度缩放
    if np.random.rand() < 0.5:
        out = out * np.random.uniform(0.9, 1.1)
    # 噪声
    if np.random.rand() < 0.5:
        out = out + np.random.randn(*out.shape).astype(np.float32) \
            * 0.02 * out.std()
    # 局部遮挡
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


def predict(net, X):
    net.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(X), 64):
            b = X[i:i + 64]
            x = np.stack([csibench_norm(a.astype(np.float32)) for a in b])
            t = torch.from_numpy(x).unsqueeze(1).permute(0, 1, 3, 2)
            outs.append(torch.softmax(net(t)["act"] / 0.7, 1).numpy())
    return np.concatenate(outs)


def main():
    torch.set_num_threads(14)
    print("=" * 78)
    print("现场数据交叉验证微调")
    print("=" * 78)

    X, y, keys = load_data()
    print(f"数据 {X.shape}   类别 {len(set(y.tolist()))}")
    from collections import Counter
    c = Counter(keys)
    for k in USE:
        print(f"  {k:<8}{c.get(k,0):>3} 组")
    print(f"  基础模型 {BASE}")

    # 回放
    print("\n加载回放数据…")
    Xr, yr, _ = load_all(verbose=False)
    rng = np.random.default_rng(0)

    # ---------- 5 折交叉验证 ----------
    print("\n" + "=" * 78)
    print("5 折交叉验证（每折用 4 组/类训练，1 组/类测试）")
    print("=" * 78)

    # 按类内序号分折
    folds = []
    for k in USE:
        idx = [i for i, kk in enumerate(keys) if kk == k]
        for fi in range(5):
            if fi < len(idx):
                folds.append((fi, idx[fi]))
    fold_ids = np.zeros(len(y), dtype=int)
    for fi, i in folds:
        fold_ids[i] = fi

    accs = []
    for fi in range(5):
        te = np.where(fold_ids == fi)[0]
        tr = np.where(fold_ids != fi)[0]
        if len(te) == 0:
            continue
        net = build_net()
        # 训练集：现场(增强) + 回放
        ds_tr = DS(X[tr], y[tr], aug=30)
        dl = DataLoader(ds_tr, batch_size=48, shuffle=True,
                        num_workers=0, drop_last=True)
        opt = torch.optim.AdamW(net.parameters(), lr=4e-4,
                                weight_decay=2e-2)
        ce = nn.CrossEntropyLoss(label_smoothing=0.05)
        net.train()
        for ep in range(14):
            for x, a in dl:
                out = net(x)
                loss = ce(out["act"], a)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                opt.step()
            # 混入回放（每 epoch 抽一批）
            bi = rng.choice(len(yr), size=192, replace=False)
            xr = np.stack([csibench_norm(Xr[j].astype(np.float32))
                           for j in bi])
            tr_t = torch.from_numpy(xr).unsqueeze(1).permute(0, 1, 3, 2)
            ar = torch.from_numpy(yr[bi])
            outr = net(tr_t)
            loss = ce(outr["act"], ar)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()

        p = predict(net, X[te])
        pred_te = p.argmax(1)
        acc = float((pred_te == y[te]).mean())
        accs.append(acc)
        shown = [UNIFIED_CN[i] for i in pred_te]
        print(f"  折{fi+1}: 测试 {len(te)} 组  准确率 {acc*100:5.1f}%  "
              f"预测 {dict(Counter(shown))}")

    print()
    print(f"  交叉验证平均准确率: {np.mean(accs)*100:.1f}%  "
          f"（各折 {[round(a*100) for a in accs]}）")

    # ---------- 全量训练最终模型 ----------
    print("\n" + "=" * 78)
    print("用全部 35 组训练最终模型")
    print("=" * 78)
    net = build_net()
    ds_tr = DS(X, y, aug=40)
    dl = DataLoader(ds_tr, batch_size=48, shuffle=True,
                    num_workers=0, drop_last=True)
    opt = torch.optim.AdamW(net.parameters(), lr=4e-4, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 20)
    ce = nn.CrossEntropyLoss(label_smoothing=0.05)
    for ep in range(20):
        net.train()
        tot, n = 0.0, 0
        for x, a in dl:
            out = net(x)
            loss = ce(out["act"], a)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            tot += loss.item() * x.size(0)
            n += x.size(0)
        bi = rng.choice(len(yr), size=384, replace=False)
        xr = np.stack([csibench_norm(Xr[j].astype(np.float32))
                       for j in bi])
        tr_t = torch.from_numpy(xr).unsqueeze(1).permute(0, 1, 3, 2)
        ar = torch.from_numpy(yr[bi])
        outr = net(tr_t)
        loss = ce(outr["act"], ar)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        tot += loss.item() * len(bi)
        n += len(bi)
        sched.step()
        if (ep + 1) % 4 == 0:
            print(f"  ep{ep+1:>2}/20  loss={tot/max(n,1):.4f}")

    # 训练集拟合度（会有过拟合，仅供参考）
    p = predict(net, X)
    acc_tr = float((p.argmax(1)[:len(y)] == y).mean())
    print(f"\n  训练集拟合 {acc_tr*100:.1f}%（交叉验证值 "
          f"{np.mean(accs)*100:.1f}% 才是可信的）")

    # 逐类看
    print("\n  各类预测分布：")
    pred = p.argmax(1)
    for k in USE:
        idx = [i for i, kk in enumerate(keys) if kk == k]
        if not idx:
            continue
        pp = [UNIFIED_CN[i] for i in pred[idx]]
        print(f"    {k:<8} → {dict(Counter(pp))}")

    torch.save({"state": net.state_dict(), "temperature": 0.7,
                "win": WIN, "n_sub": N_SUB, "arch": "cnn",
                "cv_acc": float(np.mean(accs)),
                "ts": time.strftime("%Y-%m-%d %H:%M:%S")},
               "raw/cnn_instruct.pth")
    print(f"\n✅ 已保存 raw/cnn_instruct.pth")
    print(f"   交叉验证准确率 {np.mean(accs)*100:.1f}%")
    print("=" * 78)


if __name__ == "__main__":
    main()
