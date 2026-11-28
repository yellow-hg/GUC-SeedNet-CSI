#!/usr/bin/env python3
"""闭环 P1 的矛盾：Fisher 比 0.82（说不可分）vs K=10 线性头 93.3%（说可分）。

核查：
  A. Fisher 比在不同类子集下的取值（怀疑被少数类 run 拖垮）
  B. 逐类对的二分类可分性
  C. 源/目标类中心的余弦相似度（检验"极性翻转/旋转"假说）
  D. K=10 校准实际用了几类、测试集多大
"""
from __future__ import annotations
import itertools, json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

RAW = Path(r"F:\newwork\csi_firmware\tools\raw")


def fisher(X, y):
    classes = sorted(set(y.tolist()))
    gm = X.mean(0)
    sb = sw = 0.0
    for c in classes:
        Xc = X[y == c]
        if len(Xc) < 2:
            continue
        mc = Xc.mean(0)
        sb += len(Xc) * float(np.sum((mc - gm) ** 2))
        sw += float(np.sum((Xc - mc) ** 2))
    return sb / (sw + 1e-12)


def main():
    z = np.load(str(RAW / "_paper_emb_cache.npz"), allow_pickle=True)
    emb, y, seg = z["emb"], z["y"], z["seg"]
    dom = np.array([s.split("|")[0] for s in seg])
    src = np.isin(dom, ["P1", "P2"])
    tgt = dom == "P03"
    Xs, ys, Xt, yt = emb[src], y[src], emb[tgt], y[tgt]

    print("=== P03 各类窗数 ===")
    u, c = np.unique(yt, return_counts=True)
    for a, b in zip(u, c):
        print(f"  {a}: {b} 窗")
    print(f"  源域类别: {sorted(set(ys.tolist()))}")

    res = {"p03_counts": {str(a): int(b) for a, b in zip(u, c)}}

    print("\n=== A. Fisher 比在不同类子集下 ===")
    fs_all = fisher(Xs, ys)
    ft_all = fisher(Xt, yt)
    print(f"  目标域 全部 {len(u)} 类: {ft_all:.3f}   (源 {fs_all:.3f}, 比 {ft_all/fs_all:.3f})")

    common = [x for x in sorted(set(ys.tolist())) if x in set(yt.tolist())]
    # 剔除 run（样本极少）
    keep = [x for x in common if x != "跑步"]
    m_t = np.isin(yt, keep)
    ft_3 = fisher(Xt[m_t], yt[m_t])
    m_s = np.isin(ys, keep)
    fs_3 = fisher(Xs[m_s], ys[m_s])
    print(f"  目标域 剔除 run 后的 {len(keep)} 类: {ft_3:.3f}   (源 {fs_3:.3f}, 比 {ft_3/fs_3:.3f})")
    res["fisher"] = {"all_classes": {"source": round(fs_all, 3), "target": round(ft_all, 3),
                                     "ratio": round(ft_all / fs_all, 3)},
                     "without_run": {"classes": keep, "source": round(fs_3, 3),
                                      "target": round(ft_3, 3), "ratio": round(ft_3 / fs_3, 3)}}

    print("\n=== B. 逐类对二分类可分性（源 vs 目标）===")
    pairs = {}
    for a, b in itertools.combinations(keep, 2):
        ms = np.isin(ys, [a, b])
        mt = np.isin(yt, [a, b])
        fr_s = fisher(Xs[ms], ys[ms])
        fr_t = fisher(Xt[mt], yt[mt])
        # 快速线性可分性：
        try:
            mu, sd = Xs[ms].mean(0), Xs[ms].std(0) + 1e-8
            clf = LogisticRegression(max_iter=1000).fit((Xs[ms] - mu) / sd, ys[ms])
            acc_t = accuracy_score(yt[mt], clf.predict((Xt[mt] - mu) / sd))
        except Exception:
            acc_t = float("nan")
        pairs[f"{a}-{b}"] = {"fisher_src": round(fr_s, 2), "fisher_tgt": round(fr_t, 2),
                             "src_head_on_tgt_acc": round(float(acc_t), 3)}
        print(f"  {a}-{b}: Fisher 源 {fr_s:7.2f} → 目标 {fr_t:7.2f} | 源二分类头在目标上的准确率 {acc_t*100:5.1f}%")
    res["pairs"] = pairs

    print("\n=== C. 源/目标类中心余弦相似度 ===")
    cos = {}
    for cl in common:
        cs = Xs[ys == cl].mean(0)
        ct = Xt[yt == cl].mean(0)
        v = float(np.dot(cs, ct) / (np.linalg.norm(cs) * np.linalg.norm(ct) + 1e-12))
        # 与"源域自身类中心"的余弦作参照
        others = [Xs[ys == o].mean(0) for o in common if o != cl]
        ref = max(float(np.dot(cs, o) / (np.linalg.norm(cs) * np.linalg.norm(o) + 1e-12)) for o in others) if others else float("nan")
        cos[cl] = {"cos_src_tgt_center": round(v, 3), "max_cos_src_src_other": round(ref, 3)}
        print(f"  {cl:<4} cos(源中心, 目标中心) = {v:+.3f}   源域跨类最大 cos = {ref:+.3f}")
    res["centroid_cosine"] = cos

    print("\n=== D. K=10 校准的真实口径 ===")
    pe = json.load(open(RAW / "paper_experiments.json", encoding="utf-8"))
    eb = pe["E_B_cross_room"]
    print(f"  零样本: {eb['zero_shot']['acc']*100:.2f}%  ({eb['zero_shot']['ratio']})")
    for k in ("K5", "K10", "K20"):
        v = eb["calib"].get(k, {})
        print(f"  {k}: mean={v.get('mean')}, std={v.get('std')}, n={v.get('n')}")
    # 各折类别数（若可推断）：P03 每类段数
    print("  注：run 仅 2 段，K≥5 无法执行；实际抽取时该类被跳过或取 min(K, N_c)")

    (RAW / "fisher_resolution.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n已写 raw/fisher_resolution.json")


if __name__ == "__main__":
    main()
