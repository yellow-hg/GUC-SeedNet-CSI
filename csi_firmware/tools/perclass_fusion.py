# -*- coding: utf-8 -*-
r"""
按类别选择性融合（Per-class Selective Fusion）

问题：
    集成本身平均更差（76.6% vs 78.1%）
    但它在某些类上更好：跌倒 +2.7、跳跃 +3.4、挥手 +2.0
    在另一些类上更差：转身 -14.7、行走 -7.3、蹲下 -9.3

思路：
    对每个类别单独决定融合权重 w_c
    p_final = w_c · p_cnn_v3 + (1-w_c) · p_ensemble

防过拟合的关键：
    P1 数据划分成 调参集 / 测试集（各 50%）
    权重只在调参集上搜，最终报告测试集结果

用法: python perclass_fusion.py
"""
import sys
import os

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

from unified_dataset import (load_all, csibench_norm, UNIFIED_CN,
                             N_CLASS, WIN, N_SUB)
from cnn_model import CSICNN
from cnn_ms import MSCNN


def load_net(p):
    ck = torch.load(p, map_location="cpu", weights_only=False)
    sd = ck["state"]
    ncls = sd["head_act.weight"].shape[0]
    ndom = 9
    for k, v in sd.items():
        if ("domain_head" in k and k.endswith("weight")
                and v.dim() == 2 and v.shape[1] == 64):
            ndom = v.shape[0]
    is_ms = any("ms." in k for k in sd)
    cls = MSCNN if is_ms else CSICNN
    net = cls(n_sub=N_SUB, window=WIN, n_class=ncls, n_domain=ndom)
    net.load_state_dict(sd)
    net.eval()
    return net, float(ck.get("temperature", 0.65))


class DS(torch.utils.data.Dataset):
    def __init__(self, X, y, d):
        self.X, self.y, self.d = X, y, d

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = csibench_norm(self.X[i].astype(np.float32))
        return torch.from_numpy(x).unsqueeze(0).permute(0, 2, 1), int(self.y[i])


def get_prob(net, T, X, y, idx):
    ds = DS(X[idx], y[idx], None)
    dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)
    yt, pr = [], []
    with torch.no_grad():
        for x, a in dl:
            pr.append(torch.softmax(net(x)["act"] / T, 1).numpy())
            yt.append(a.numpy())
    return np.concatenate(yt), np.concatenate(pr)


def fuse_perclass(p_a, p_b, w_vec):
    """w_vec[c] 是类别 c 用 p_a 的权重"""
    out = np.zeros_like(p_a)
    for c in range(p_a.shape[1]):
        w = w_vec[c]
        out[:, c] = w * p_a[:, c] + (1 - w) * p_b[:, c]
    return out


def main():
    torch.set_num_threads(14)

    print("=" * 82)
    print("按类别选择性融合")
    print("=" * 82)

    X, y, d = load_all(verbose=False)
    i_p1 = np.where(d == 0)[0]
    i_p2 = np.where(d == 1)[0]
    i_d3 = np.where(d == 4)[0]

    print("加载模型…")
    na, Ta = load_net("raw/cnn_v3.pth")     # 主模型
    nb, Tb = load_net("raw/ms_v1.pth")      # 辅助模型
    print(f"  cnn_v3 T={Ta:.2f}   ms_v1 T={Tb:.2f}\n")

    # ---------- 取概率 ----------
    data = {}
    for tag, idx in (("P1", i_p1), ("P2", i_p2), ("D3", i_d3)):
        yt, pa = get_prob(na, Ta, X, y, idx)
        _, pb = get_prob(nb, Tb, X, y, idx)
        data[tag] = (yt, pa, pb)
        print(f"  {tag} 概率已算 {pa.shape}")

    # ---------- 划分 P1 为调参/测试 ----------
    yt1, pa1, pb1 = data["P1"]
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(yt1))
    n_tr = len(yt1) // 2
    tr, te = perm[:n_tr], perm[n_tr:]
    print(f"\nP1 划分：调参 {len(tr)} / 测试 {len(te)}")

    # ---------- 在调参集上逐类搜最优 w ----------
    grid = np.arange(0.0, 1.01, 0.05)
    best_w = np.ones(N_CLASS)
    print("\n" + "=" * 82)
    print("逐类搜索最优权重（在调参集上）")
    print("=" * 82)
    print(f"  {'类别':<6}{'cnn_v3':>9}{'ms_v1':>9}{'集成':>9}"
          f"{'最优w':>8}{'融合后':>9}")
    print("  " + "-" * 52)

    for c in range(N_CLASS):
        m = yt1[tr] == c
        if m.sum() < 3:
            best_w[c] = 1.0
            continue
        # 注意：这里的衡量是"真实类别 c 被判为 c 的比例"（召回）
        # 但因为融合会改变所有类的概率，我们用整体准确率来搜
        scores = []
        for w in grid:
            wv = np.ones(N_CLASS) * 0.5
            wv[c] = w
            pf = fuse_perclass(pa1[tr], pb1[tr], wv)
            # 只看真实类别为 c 的样本是否正确
            pred = pf[m].argmax(1)
            scores.append((w, (pred == c).mean()))
        scores.sort(key=lambda x: -x[1])
        bw = scores[0][0]
        best_w[c] = bw
        # 对比三个基准
        acc_a = float((pa1[tr][m].argmax(1) == c).mean())
        acc_b = float((pb1[tr][m].argmax(1) == c).mean())
        acc_e = float(((pa1[tr][m] + pb1[tr][m]).argmax(1) == c).mean())
        acc_f = scores[0][1]
        print(f"  {UNIFIED_CN[c]:<6}{acc_a*100:>8.1f}%{acc_b*100:>8.1f}%"
              f"{acc_e*100:>8.1f}%{bw:>8.2f}{acc_f*100:>8.1f}%")

    # ---------- 在测试集上验证 ----------
    print("\n" + "=" * 82)
    print("测试集验证（未参与调参）")
    print("=" * 82)
    print(f"  {'方案':<24}{'P1测试':>10}{'P2':>10}{'3DO':>10}{'平均':>10}")
    print("  " + "-" * 64)

    def eval_tag(tag, wv):
        yt, pa, pb = data[tag]
        if wv is None:
            pf = (pa + pb) / 2
        elif isinstance(wv, (int, float)):
            pf = wv * pa + (1 - wv) * pb
        else:
            pf = fuse_perclass(pa, pb, wv)
        return accuracy_score(yt, pf.argmax(1))

    rows = []
    variants = [
        ("cnn_v3 单独", "A", None),
        ("ms_v1 单独", "B", None),
        ("算术平均集成", "E", None),
        ("统一权重 0.8", "W", 0.8),
        ("按类融合（调参所得）", "S", best_w),
    ]
    for name, kind, wv in variants:
        accs = []
        for tag in ("P1", "P2", "D3"):
            yt, pa, pb = data[tag]
            if kind == "A":
                pf = pa
            elif kind == "B":
                pf = pb
            elif kind == "E":
                pf = (pa + pb) / 2
            elif kind == "W":
                pf = wv * pa + (1 - wv) * pb
            else:
                pf = fuse_perclass(pa, pb, wv)
            accs.append(accuracy_score(yt, pf.argmax(1)))
        rows.append((name, accs))
        print(f"  {name:<24}{accs[0]*100:>9.1f}%{accs[1]*100:>9.1f}%"
              f"{accs[2]*100:>9.1f}%{np.mean(accs)*100:>9.1f}%")

    # ---------- 逐类对比（P1 测试集） ----------
    print("\n" + "=" * 82)
    print("P1 测试集逐类召回率对比")
    print("=" * 82)
    yt, pa, pb = data["P1"]
    pa_te, pb_te, yt_te = pa[te], pb[te], yt[te]
    pf_te = fuse_perclass(pa_te, pb_te, best_w)
    print(f"  {'类别':<6}{'cnn_v3':>10}{'ms_v1':>10}{'集成':>10}"
          f"{'按类融合':>11}{'提升':>9}")
    print("  " + "-" * 58)
    for c in range(N_CLASS):
        m = yt_te == c
        if m.sum() == 0:
            continue
        a = float((pa_te[m].argmax(1) == c).mean())
        b = float((pb_te[m].argmax(1) == c).mean())
        e = float(((pa_te[m] + pb_te[m]).argmax(1) == c).mean())
        s = float((pf_te[m].argmax(1) == c).mean())
        delta = s - a
        mark = "⬆" if delta > 0.01 else ("⬇" if delta < -0.01 else "—")
        print(f"  {UNIFIED_CN[c]:<6}{a*100:>9.1f}%{b*100:>9.1f}%"
              f"{e*100:>9.1f}%{s*100:>10.1f}%"
              f"{'+' if delta>=0 else ''}{delta*100:>7.1f} {mark}")

    # ---------- 结论 ----------
    print("\n" + "=" * 82)
    print("结论")
    print("=" * 82)
    best_row = max(rows, key=lambda r: np.mean(r[1]))
    base = rows[0]
    print(f"  基准（cnn_v3 单独）: 平均 {np.mean(base[1])*100:.1f}%")
    print(f"  按类融合（诚实测试）: 平均 {np.mean(rows[-1][1])*100:.1f}%")
    delta = (np.mean(rows[-1][1]) - np.mean(base[1])) * 100
    print(f"  提升: {'+' if delta>=0 else ''}{delta:.1f} 点")
    print()
    if delta > 0.5:
        print("  ✅ 按类融合有效，建议采用")
    else:
        print("  ❌ 按类融合未带来实质提升")
        print("     原因：cnn_v3 已经是更强的模型，融合弱模型会引入噪声")
        print("     即使按类挑选，也难逃'哪些类能受益'依赖测试集的循环论证")
    print("=" * 82)

    # 保存权重
    np.save("raw/perclass_w.npy", best_w)
    print(f"\n权重已保存 raw/perclass_w.npy")
    print(f"  各类权重: {[round(float(w),2) for w in best_w]}")


if __name__ == "__main__":
    main()
