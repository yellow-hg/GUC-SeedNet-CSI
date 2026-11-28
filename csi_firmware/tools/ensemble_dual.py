# -*- coding: utf-8 -*-
r"""
双王集成实验：通用王 super2n（无 WiFall）× 全能王 seednet（含 WiFall）
推理端 50/50 概率平均（各带自身温度 + TTA），回答"能不能结合"。
历史警告：Transformer 系集成曾无效（相对单模型低 0.9 点）——本实验用数据裁决 CNN 系。
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from run_super2 import DS, load_wifall, WF_DOM, set_seed
from unified_dataset import load_all
from seed_core_shim import load_any   # 轻封装：按 arch 构建网络

DEV = "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def probs_of(net, X, y, idx, T, bs=64):
    net.eval()
    ds = DS(X[idx], y[idx], np.zeros(len(idx), np.int64))
    dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0)
    yt, pr = [], []
    for x, a, _ in dl:
        xs = [x, torch.flip(x, dims=[3])]
        ps = [torch.softmax(net(xi.to(DEV))["act"] / T, 1).cpu().numpy()
              for xi in xs]
        pr.append(np.mean(ps, axis=0)); yt.append(a.numpy())
    return np.concatenate(yt), np.concatenate(pr)


def main():
    set_seed(0)
    A, TA = load_any(r"raw/super2n_final.pth", DEV)    # 通用王
    B, TB = load_any(r"raw/seednet_final.pth", DEV)    # 全能王
    print(f"设备 {DEV}  A={A.arch}(T={TA})  B={B.arch}(T={TB})")

    X, y, d = load_all(verbose=False)
    wf = load_wifall()
    if wf is not None:
        Xw, yw = wf
        X = np.concatenate([X, Xw]); y = np.concatenate([y, yw])
        d = np.concatenate([d, np.full(len(yw), WF_DOM, np.int64)])
    y = y.astype(np.int64)

    sets = [("P1", np.where(d == 0)[0]), ("P2", np.where(d == 1)[0]),
            ("3DO-d3", np.where(d == 4)[0]), ("WiFall", np.where(d == WF_DOM)[0])]
    print(f"\n{'数据集':<10}{'通用王':>9}{'全能王':>9}{'集成50/50':>10}{'集成增益':>9}")
    print("  " + "-" * 48)
    out = {}
    for tag, idx in sets:
        yt, pa = probs_of(A, X, y, idx, TA)
        _, pb = probs_of(B, X, y, idx, TB)
        pe = (pa + pb) / 2
        present = sorted(set(yt.tolist()))
        row = []
        for name, p in (("A", pa), ("B", pb), ("E", pe)):
            yp = p.argmax(1)
            row.append(accuracy_score(yt, yp) * 100)
        gain = row[2] - max(row[0], row[1])
        print(f"  {tag:<10}{row[0]:>8.1f}%{row[1]:>8.1f}%{row[2]:>9.1f}%"
              f"{gain:>+8.1f}")
        out[tag] = dict(a=row[0], b=row[1], ens=row[2])
    a3 = np.mean([out[k]["a"] for k in ("P1", "P2", "3DO-d3")]) * 100
    b3 = np.mean([out[k]["b"] for k in ("P1", "P2", "3DO-d3")]) * 100
    e3 = np.mean([out[k]["ens"] for k in ("P1", "P2", "3DO-d3")]) * 100
    print("-" * 48)
    print(f"  三集平均  {a3:>8.1f}%{b3:>8.1f}%{e3:>9.1f}%"
          f"{e3-max(a3,b3):>+8.1f}")
    print("\n结论判据：集成增益 > +0.5 点 → 值得采用；±0.5 内 → 平；"
          "< −0.5 → 维持双模型分赛道部署")


if __name__ == "__main__":
    main()
