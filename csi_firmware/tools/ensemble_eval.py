# -*- coding: utf-8 -*-
r"""
模型集成 —— v1 + v2b（可选加 v3）

试四种融合策略：
  · 算术平均
  · 几何平均
  · 按验证精度加权
  · 最大置信度选择

目标：同时保住 P1（v1 强）和 P2（v2b 强）

用法: python ensemble_eval.py
"""
import sys
import os
import itertools

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from unified_dataset import load_all, UNIFIED_CN, N_CLASS, WIN, N_SUB
from train_pro2 import AugDS
from shouwangnet_v3 import ShouWangNetV3
from shouwangnet_v4 import ShouWangNetV4

CANDS = {
    "v1": ("raw/pro_v1.pth", "v3"),
    "v2b": ("raw/pro_v2b.pth", "v3"),
    "v3": ("raw/pro_v3.pth", "v4"),
    "cnn": ("raw/cnn_v1.pth", "cnn"),
}


def load_cand(name, dev):
    path, arch = CANDS[name]
    if not os.path.exists(path):
        return None
    ck = torch.load(path, map_location=dev, weights_only=False)
    if arch == "v3":
        net = ShouWangNetV3(n_sub=N_SUB, window=WIN, n_class=N_CLASS,
                            n_domain=9, use_domain_head=True)
    elif arch == "cnn":
        from cnn_model import CSICNN
        net = CSICNN(n_sub=N_SUB, window=WIN, n_class=N_CLASS)
    else:
        net = ShouWangNetV4(n_sub=N_SUB, window=WIN, n_class=N_CLASS)
    net.load_state_dict(ck["state"])
    net.eval().to(dev)
    return net, float(ck.get("temperature", 1.0))


def get_probs(net, T, X, y, d, idx, dev, bs=64):
    ds = AugDS(X[idx], y[idx], d[idx], augment=False)
    dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0)
    yt, pr = [], []
    with torch.no_grad():
        for x, a, _ in dl:
            lo = net(x.to(dev))["act"] / T
            pr.append(torch.softmax(lo, 1).cpu().numpy())
            yt.append(a.numpy())
    return np.concatenate(yt), np.concatenate(pr)


def cov_acc(yt, prob, thr):
    yp = prob.argmax(1)
    conf = prob.max(1)
    keep = conf >= thr
    if keep.sum() == 0:
        return 0.0, 0.0
    return keep.mean(), accuracy_score(yt[keep], yp[keep])


def main():
    dev = "cpu"
    torch.set_num_threads(14)

    print("=" * 84)
    print("模型集成实验")
    print("=" * 84)

    X, y, d = load_all(verbose=False)
    i_p1 = np.where(d == 0)[0]
    i_p2 = np.where(d == 1)[0]
    i_d3 = np.where(d == 4)[0]
    print(f"数据 {X.shape}\n")

    # 加载可用模型
    nets = {}
    for name in ("v1", "v2b", "v3", "cnn"):
        r = load_cand(name, dev)
        if r is None:
            print(f"  {name} 模型不存在，跳过")
            continue
        nets[name] = r
        print(f"  {name} 已加载 (T={r[1]:.2f})")
    if len(nets) < 2:
        print("可用模型不足 2 个")
        return
    print()

    # 预先算好每个模型在每个域的 probs
    P = {}
    Y = {}
    for name, (net, T) in nets.items():
        for tag, idx in (("P1", i_p1), ("P2", i_p2), ("D3", i_d3)):
            yt, pr = get_probs(net, T, X, y, d, idx, dev)
            P[(name, tag)] = pr
            Y[tag] = yt
        print(f"  {name} probs 已算")

    # ---------------- 策略 1: 算术平均 ----------------
    print("\n" + "=" * 84)
    print("策略对比")
    print("=" * 84)
    print(f"  {'组合':<22}{'P1':>10}{'P2':>10}{'3DO':>10}{'平均':>10}")
    print("  " + "-" * 62)

    combos = []
    for r in range(2, len(nets) + 1):
        for c in itertools.combinations(nets.keys(), r):
            combos.append(c)

    best = None
    for combo in combos:
        label = "+".join(combo)
        accs = []
        for tag in ("P1", "P2", "D3"):
            prob = np.mean([P[(n, tag)] for n in combo], axis=0)
            accs.append(accuracy_score(Y[tag], prob.argmax(1)))
        avg = np.mean(accs)
        print(f"  {'均值 ' + label:<22}{accs[0]*100:>9.1f}%"
              f"{accs[1]*100:>9.1f}%{accs[2]*100:>9.1f}%{avg*100:>9.1f}%")
        if best is None or avg > best[1]:
            best = (("avg", combo), avg, accs)

    # ---------------- 策略 2: 几何平均 ----------------
    for combo in combos:
        label = "+".join(combo)
        accs = []
        for tag in ("P1", "P2", "D3"):
            ps = [np.clip(P[(n, tag)], 1e-9, 1) for n in combo]
            prob = np.exp(np.mean([np.log(p) for p in ps], axis=0))
            prob = prob / prob.sum(1, keepdims=True)
            accs.append(accuracy_score(Y[tag], prob.argmax(1)))
        avg = np.mean(accs)
        print(f"  {'几何 ' + label:<22}{accs[0]*100:>9.1f}%"
              f"{accs[1]*100:>9.1f}%{accs[2]*100:>9.1f}%{avg*100:>9.1f}%")
        if avg > best[1]:
            best = (("geo", combo), avg, accs)

    # ---------------- 策略 3: 按单模型精度加权 ----------------
    # 用 P1/P2/D3 的平均精度作为权重（注意：这是上界，实际应用要留验证集）
    single = {}
    for n in nets:
        a = [accuracy_score(Y[t], P[(n, t)].argmax(1)) for t in ("P1", "P2", "D3")]
        single[n] = np.mean(a)

    print()
    for combo in combos:
        label = "+".join(combo)
        w = np.array([single[n] for n in combo])
        w = w / w.sum()
        accs = []
        for tag in ("P1", "P2", "D3"):
            prob = sum(w[i] * P[(combo[i], tag)] for i in range(len(combo)))
            accs.append(accuracy_score(Y[tag], prob.argmax(1)))
        avg = np.mean(accs)
        print(f"  {'加权 ' + label:<22}{accs[0]*100:>9.1f}%"
              f"{accs[1]*100:>9.1f}%{accs[2]*100:>9.1f}%{avg*100:>9.1f}%")
        if avg > best[1]:
            best = (("wavg", combo), avg, accs)

    # ---------------- 策略 4: 最大置信度选择 ----------------
    print()
    for combo in combos:
        label = "+".join(combo)
        accs = []
        for tag in ("P1", "P2", "D3"):
            stack = np.stack([P[(n, tag)] for n in combo])   # [k, N, C]
            conf = stack.max(2)                              # [k, N]
            pick = conf.argmax(0)                            # [N]
            prob = stack[pick, np.arange(stack.shape[1])]
            accs.append(accuracy_score(Y[tag], prob.argmax(1)))
        avg = np.mean(accs)
        print(f"  {'最大置信 ' + label:<20}{accs[0]*100:>9.1f}%"
              f"{accs[1]*100:>9.1f}%{accs[2]*100:>9.1f}%{avg*100:>9.1f}%")
        if avg > best[1]:
            best = (("maxconf", combo), avg, accs)

    # ---------------- 最优方案的拒识曲线 ----------------
    (strategy, combo), _, accs = best
    print("\n" + "=" * 84)
    print(f"最优方案: {strategy} {'+'.join(combo)}")
    print(f"  P1 {accs[0]*100:.1f}%  P2 {accs[1]*100:.1f}%  "
          f"3DO {accs[2]*100:.1f}%  平均 {np.mean(accs)*100:.1f}%")
    print("=" * 84)

    def fuse(tag):
        if strategy == "avg":
            return np.mean([P[(n, tag)] for n in combo], axis=0)
        if strategy == "geo":
            ps = [np.clip(P[(n, tag)], 1e-9, 1) for n in combo]
            p = np.exp(np.mean([np.log(q) for q in ps], axis=0))
            return p / p.sum(1, keepdims=True)
        if strategy == "wavg":
            w = np.array([single[n] for n in combo])
            w = w / w.sum()
            return sum(w[i] * P[(combo[i], tag)] for i in range(len(combo)))
        stack = np.stack([P[(n, tag)] for n in combo])
        conf = stack.max(2)
        pick = conf.argmax(0)
        return stack[pick, np.arange(stack.shape[1])]

    print("\n拒识曲线")
    print(f"  {'阈值':>6}{'P1覆盖':>10}{'P1内acc':>10}"
          f"{'P2覆盖':>10}{'P2内acc':>10}{'3DO覆盖':>10}{'3DO内acc':>10}")
    print("  " + "-" * 66)
    for thr in (0.0, 0.4, 0.5, 0.6, 0.7, 0.8):
        row = f"  {thr:>6.1f}"
        for tag in ("P1", "P2", "D3"):
            c, a = cov_acc(Y[tag], fuse(tag), thr)
            row += f"{c*100:>9.1f}%{a*100:>9.1f}%"
        print(row)

    # 每个单模型对比
    print("\n" + "=" * 84)
    print("单模型 vs 集成")
    print("=" * 84)
    print(f"  {'模型':<22}{'P1':>10}{'P2':>10}{'3DO':>10}{'平均':>10}")
    print("  " + "-" * 62)
    for n in nets:
        a = [accuracy_score(Y[t], P[(n, t)].argmax(1)) for t in ("P1", "P2", "D3")]
        print(f"  {n:<22}{a[0]*100:>9.1f}%{a[1]*100:>9.1f}%"
              f"{a[2]*100:>9.1f}%{np.mean(a)*100:>9.1f}%")
    print(f"  {'集成(' + strategy + ')':<20}{accs[0]*100:>9.1f}%"
          f"{accs[1]*100:>9.1f}%{accs[2]*100:>9.1f}%{np.mean(accs)*100:>9.1f}%")
    print("=" * 84)

    # 保存最优方案元信息
    import json
    meta = {"strategy": strategy, "combo": list(combo),
            "acc": {"P1": float(accs[0]), "P2": float(accs[1]),
                    "D3": float(accs[2])},
            "single_acc": {k: float(v) for k, v in single.items()}}
    with open("raw/ensemble_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"\n✅ 集成配置已保存 raw/ensemble_meta.json")


if __name__ == "__main__":
    main()
