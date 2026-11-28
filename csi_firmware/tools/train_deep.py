# -*- coding: utf-8 -*-
r"""
守望-Net 训练与评估

三种协议：
    P1-A 同位置 5 折（按【段】划分，防止窗口泄漏）
    P1-B 跨位置：P1 训练 → P2 测试
    P1-C 多任务 vs 单任务对比

用法:
    python train_deep.py                 # 全部跑一遍
    python train_deep.py --epochs 20     # 指定轮数
    python train_deep.py --quick         # 快速验证（2 轮）
"""
import sys
import os
import time
import argparse

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, classification_report)

from deep_model import (ShouWangNet, CSIDataset, build_samples,
                        CLASS_CN, CLASS_LIST)


def set_seed(s=0):
    np.random.seed(s)
    torch.manual_seed(s)


# ------------------------------------------------------------
# 训练一个 epoch
# ------------------------------------------------------------
def run_epoch(net, loader, opt, device, train=True, multi=True,
              w_act=1.0, w_aux=0.3):
    net.train(train)
    tot, n = 0.0, 0
    ce = nn.CrossEntropyLoss()
    preds, trues = [], []
    for x, a, l, p in loader:
        x = x.to(device)
        a = a.to(device); l = l.to(device); p = p.to(device)
        with torch.set_grad_enabled(train):
            out = net(x)
            loss = w_act * ce(out["act"], a)
            if multi:
                loss = loss + w_aux * ce(out["loc"], l) \
                            + w_aux * ce(out["pres"], p)
            if train:
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                opt.step()
        tot += loss.item() * x.size(0)
        n += x.size(0)
        preds.append(out["act"].argmax(1).cpu().numpy())
        trues.append(a.cpu().numpy())
    return tot / max(n, 1), np.concatenate(preds), np.concatenate(trues)


def _get_window(ds):
    """从 Dataset 或 Subset 里取出窗口长度"""
    d = ds
    for _ in range(5):
        if hasattr(d, "window"):
            return d.window
        if hasattr(d, "dataset"):
            d = d.dataset
            continue
        break
    return 400


def train_model(tr_ds, va_ds, epochs=15, lr=1e-3, bs=16, multi=True,
                device="cpu", verbose=True):
    net = ShouWangNet(n_sub=64, window=_get_window(tr_ds),
                      n_act=8, n_loc=2, n_pres=2).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    tr = DataLoader(tr_ds, batch_size=bs, shuffle=True, num_workers=0)
    va = DataLoader(va_ds, batch_size=bs, shuffle=False, num_workers=0)

    best, best_state = -1, None
    for ep in range(epochs):
        t0 = time.time()
        tl, _, _ = run_epoch(net, tr, opt, device, True, multi)
        sched.step()
        if len(va_ds) > 0:
            vl, vp, vt = run_epoch(net, va, None, device, False, multi)
            vacc = accuracy_score(vt, vp)
        else:
            vl, vacc = 0.0, 0.0
        if verbose:
            print(f"    ep{ep+1:>2}/{epochs}  train_loss={tl:.4f}  "
                  f"val_acc={vacc*100:5.1f}%  ({time.time()-t0:.0f}s)")
        if vacc > best:
            best = vacc
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
    if best_state:
        net.load_state_dict(best_state)
    return net, best


def evaluate(net, ds, device="cpu", bs=16):
    net.eval()
    dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0)
    _, yp, yt = run_epoch(net, dl, None, device, False, False)
    return yt, yp


# ------------------------------------------------------------
# 协议 A：同位置 5 折（按段划分）
# ------------------------------------------------------------
def protocol_same_position(samples, epochs, device, multi=True):
    print("\n" + "=" * 74)
    print(f"[协议 A] 同位置 5 折  （多任务={multi}）")
    print("=" * 74)

    # 按段分组：每个 (session, tag, 序号) 是一个独立段
    seg_keys = []
    for s in samples:
        seg_keys.append((s["session"], s["tag"],
                         os.path.basename(s["path"])))
    uniq = sorted(set(seg_keys))
    seg2idx = {k: i for i, k in enumerate(uniq)}
    seg_label = {}
    for s, k in zip(samples, seg_keys):
        seg_label[k] = s["act"]

    # 建全量数据集，记录每个窗口来自哪个文件
    ds = CSIDataset(samples, window=100, stride=100, normalize=True)

    # 文件（段）级分组：每个 CSV 是一个独立段
    path2seg = {}
    for path, act, loc, pres, st, pad in ds.index:
        if path not in path2seg:
            # 用文件名（不含扩展名）作为段 id
            path2seg[path] = os.path.splitext(os.path.basename(path))[0]
    seg_names = sorted(set(path2seg.values()))
    seg2id = {k: i for i, k in enumerate(seg_names)}

    win_seg = np.array([seg2id[path2seg[ds.index[i][0]]]
                        for i in range(len(ds.index))], dtype=np.int64)
    win_lab = np.array([ds.index[i][1] for i in range(len(ds.index))],
                       dtype=np.int64)

    # 段级标签（每个段一个类）
    name2lab = {}
    for s in samples:
        key = os.path.splitext(os.path.basename(s["path"]))[0]
        name2lab[key] = s["act"]
    seg_lab = np.array([name2lab[k] for k in seg_names], dtype=np.int64)

    print(f"  段数 {len(seg_names)}，窗口数 {len(ds.index)}")

    skf = StratifiedKFold(5, shuffle=True, random_state=0)
    accs, baccs = [], []
    all_t, all_p = [], []
    for fold, (tri, vai) in enumerate(skf.split(np.zeros(len(seg_lab)),
                                                seg_lab)):
        tr_win = np.isin(win_seg, tri)
        va_win = np.isin(win_seg, vai)
        tr_ds = Subset(ds, np.where(tr_win)[0])
        va_ds = Subset(ds, np.where(va_win)[0])
        print(f"  --- 折 {fold+1}/5  训练 {len(tr_ds)} 窗口 / 测试 {len(va_ds)} 窗口")
        net, _ = train_model(tr_ds, va_ds, epochs=epochs, multi=multi,
                             device=device, verbose=True)
        yt, yp = evaluate(net, va_ds, device)
        a = accuracy_score(yt, yp)
        b = balanced_accuracy_score(yt, yp)
        accs.append(a); baccs.append(b)
        all_t.append(yt); all_p.append(yp)
        print(f"      折准确率 {a*100:.1f}%  平衡 {b*100:.1f}%")

    accs = np.array(accs)
    print(f"\n  >>> 同位置 5 折: {accs.mean()*100:.1f}% "
          f"± {accs.std()*100:.1f}%   平衡 {np.mean(baccs)*100:.1f}%")
    return accs.mean()


# ------------------------------------------------------------
# 协议 B：跨位置
# ------------------------------------------------------------
def protocol_cross_position(samples, epochs, device, multi=True):
    print("\n" + "=" * 74)
    print(f"[协议 B] 跨位置：P1 训练 → P2 测试  （多任务={multi}）")
    print("=" * 74)
    s1 = [s for s in samples if s["session"] == "p1"]
    s2 = [s for s in samples if s["session"] == "p2"]
    if not s1 or not s2:
        print("  缺 P1 或 P2 数据")
        return 0.0
    ds1 = CSIDataset(s1, window=100, stride=100)
    ds2 = CSIDataset(s2, window=100, stride=100)
    # 切 10% 做验证
    n1 = len(ds1)
    idx = np.random.default_rng(0).permutation(n1)
    cut = int(n1 * 0.9)
    tr = Subset(ds1, idx[:cut])
    va = Subset(ds1, idx[cut:])
    print(f"  训练 {len(tr)} / 验证 {len(va)} / 测试(P2) {len(ds2)} 窗口")
    net, _ = train_model(tr, va, epochs=epochs, multi=multi,
                         device=device, verbose=True)
    yt, yp = evaluate(net, ds2, device)
    a = accuracy_score(yt, yp)
    b = balanced_accuracy_score(yt, yp)
    print(f"\n  >>> 跨位置准确率: {a*100:.1f}%   平衡 {b*100:.1f}%")
    print(f"      基线(多数类): {max(np.bincount(yt))/len(yt)*100:.1f}%")
    print("\n  每类 F1:")
    f1 = f1_score(yt, yp, average=None, labels=range(8), zero_division=0)
    for i, cn in enumerate(CLASS_CN):
        print(f"    {cn:<4} {f1[i]:.2f}")
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only-cross", action="store_true")
    ap.add_argument("--only-same", action="store_true")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    if args.quick:
        args.epochs = 2

    set_seed(0)
    torch.set_num_threads(14)
    dev = args.device

    print("=" * 74)
    print("守望-Net 训练与评估")
    print("=" * 74)
    print(f"设备: {dev}   线程: {torch.get_num_threads()}   "
          f"轮数: {args.epochs}")

    samples = build_samples(("p1", "p2"))
    print(f"数据: {len(samples)} 个 CSV")

    t0 = time.time()
    a_same_mt, a_cross_mt = 0.0, 0.0
    if not args.only_cross:
        a_same_mt = protocol_same_position(samples, args.epochs, dev,
                                           multi=True)
        print(f"\n[耗时] 协议A(多任务) {time.time()-t0:.0f} 秒")
    if not args.only_same:
        t1 = time.time()
        a_cross_mt = protocol_cross_position(samples, args.epochs, dev,
                                             multi=True)
        print(f"\n[耗时] 协议B(多任务) {time.time()-t1:.0f} 秒")

    print("\n" + "=" * 74)
    print("汇总（对比之前的随机森林基线）")
    print("=" * 74)
    print(f"  {'方法':<28}{'同位置':>12}{'跨位置':>12}")
    print("  " + "-" * 50)
    print(f"  {'手工特征 26 维 + 随机森林':<28}{'75.2%':>12}{'15.2%':>12}")
    print(f"  {'守望-Net（端到端+多任务）':<28}"
          f"{a_same_mt*100:>11.1f}%{a_cross_mt*100:>11.1f}%")
    print("=" * 74)


if __name__ == "__main__":
    main()

