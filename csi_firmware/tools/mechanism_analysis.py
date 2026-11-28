#!/usr/bin/env python3
"""机制分析 + 零标签修复：
  ① 定量刻画站点偏移 vs 受试者偏移（质心位移、类内/类间散度、Fisher 比）
  ② 零标签特征重定心 / CORAL 能否修复？跨站点 vs 跨受试者是否同样有效？

输出 raw/mechanism_analysis.json + figures/fig9_mechanism_{en,zh}.png
"""
from __future__ import annotations
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.manifold import TSNE

RAW = Path(r"F:\newwork\csi_firmware\tools\raw")
BASE = Path(r"F:\newwork\论文-2026")


def fit_head(Xtr, ytr, Xte, yte):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    clf = LogisticRegression(max_iter=2000, C=1.0).fit((Xtr - mu) / sd, ytr)
    pred = clf.predict((Xte - mu) / sd)
    return accuracy_score(yte, pred)


def centroid_shift(Xs, ys, Xt, yt, ytr_classes):
    """质心位移：同类别的源/目标质心距离的平均；以及整体均值位移。"""
    common = [c for c in ytr_classes if c in set(yt.tolist())]
    ds = []
    gm_s, gm_t = Xs.mean(0), Xt.mean(0)
    for c in common:
        a = Xs[ys == c].mean(0)
        b = Xt[yt == c].mean(0)
        ds.append(float(np.linalg.norm(a - b)))
    return (float(np.mean(ds)) if ds else float("nan"),
            float(np.linalg.norm(gm_s - gm_t)), common)


def fisher_ratio(X, y):
    """类间散度 / 类内散度（越大越可分）。"""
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


def recenter(Xs, Xt):
    """零标签重定心：把目标域整体平移到源域均值。"""
    return Xt - Xt.mean(0) + Xs.mean(0)


def coral(Xs, Xt, eps=1.0):
    """零标签 CORAL：用目标域协方差白化、再用源域协方差着色。"""
    def cov(X):
        return np.cov(X, rowvar=False) + eps * np.eye(X.shape[1])
    Cs, Ct = cov(Xs), cov(Xt)
    def inv_sqrt(C):
        w, V = np.linalg.eigh(C)
        w = np.clip(w, 1e-8, None)
        return V @ np.diag(w ** -0.5) @ V.T
    A = inv_sqrt(Ct) @ np.linalg.matrix_power(Cs, 0)
    # 目标 → 白化 → 源协方差
    W = inv_sqrt(Ct)
    Cs_sqrt = np.linalg.eigh(Cs)[1] @ np.diag(np.clip(np.linalg.eigh(Cs)[0], 1e-8, None) ** 0.5) @ np.linalg.eigh(Cs)[1].T
    return (Xt - Xt.mean(0)) @ W.T @ Cs_sqrt + Xs.mean(0)


def main():
    z = np.load(str(RAW / "_paper_emb_cache.npz"), allow_pickle=True)
    emb, y, seg = z["emb"], z["y"], z["seg"]
    dom = np.array([s.split("|")[0] for s in seg])

    src = np.isin(dom, ["P1", "P2"])
    tgt = dom == "P03"
    Xs, ys = emb[src], y[src]
    Xt, yt = emb[tgt], y[tgt]
    classes = sorted(set(ys.tolist()))

    res = {"n_source": int(src.sum()), "n_target": int(tgt.sum())}

    # ── 站点：零标签修复效果 ──
    base = fit_head(Xs, ys, Xt, yt)
    rec = fit_head(Xs, ys, recenter(Xs, Xt), yt)
    try:
        cor = fit_head(Xs, ys, coral(Xs, Xt), yt)
    except Exception:
        cor = float("nan")
    cshift, gshift, common = centroid_shift(Xs, ys, Xt, yt, classes)
    fs, ft = fisher_ratio(Xs, ys), fisher_ratio(Xt, yt)

    res["site"] = {
        "zero_shot": round(base, 4),
        "recenter_zero_label": round(rec, 4),
        "coral_zero_label": None if cor != cor else round(cor, 4),
        "delta_recenter_pp": round((rec - base) * 100, 2),
        "centroid_shift": round(cshift, 3),
        "global_mean_shift": round(gshift, 3),
        "fisher_source": round(fs, 4),
        "fisher_target": round(ft, 4),
        "fisher_ratio_target_over_source": round(ft / fs, 3),
        "shared_classes": common,
    }
    print(f"站点：零样本 {base*100:.2f}% → 重定心 {rec*100:.2f}% ({'+' if rec>base else ''}{(rec-base)*100:.1f}) "
          f"→ CORAL {cor*100:.2f}%")
    print(f"    质心位移 {cshift:.2f} | 整体均值位移 {gshift:.2f} | Fisher 源 {fs:.2f} 目标 {ft:.2f} (比值 {ft/fs:.2f})")

    # ── 受试者：同样做零标签修复 ──
    z2 = np.load(str(RAW / "_loso_emb_cache.npz"), allow_pickle=True)
    E = z2["emb"]
    import loso_own_corpus as L
    items = L.collect()
    ys2 = np.array([it["label"] for it in items])
    ss2 = np.array([it["subj"] for it in items])
    accs, recs, corls, shifts, fr = [], [], [], [], []
    for k in sorted(set(ss2.tolist())):
        tr, te = ss2 != k, ss2 == k
        a = fit_head(E[tr], ys2[tr], E[te], ys2[te])
        b = fit_head(E[tr], ys2[tr], recenter(E[tr], E[te]), ys2[te])
        try:
            c = fit_head(E[tr], ys2[tr], coral(E[tr], E[te]), ys2[te])
        except Exception:
            c = float("nan")
        cs_, gs_, _ = centroid_shift(E[tr], ys2[tr], E[te], ys2[te], sorted(set(ys2[tr].tolist())))
        accs.append(a); recs.append(b); corls.append(c); shifts.append(cs_)
        fr.append(fisher_ratio(E[te], ys2[te]) / fisher_ratio(E[tr], ys2[tr]))
    res["subject"] = {
        "zero_shot_mean": round(float(np.mean(accs)), 4),
        "recenter_mean": round(float(np.mean(recs)), 4),
        "coral_mean": round(float(np.nanmean(corls)), 4),
        "delta_recenter_pp": round((np.mean(recs) - np.mean(accs)) * 100, 2),
        "centroid_shift_mean": round(float(np.mean(shifts)), 3),
        "fisher_ratio_target_over_source_mean": round(float(np.mean(fr)), 3),
    }
    print(f"受试者：零适配 {np.mean(accs)*100:.2f}% → 重定心 {np.mean(recs)*100:.2f}% "
          f"({'+' if np.mean(recs)>np.mean(accs) else ''}{(np.mean(recs)-np.mean(accs))*100:.1f})"
          f" → CORAL {np.nanmean(corls)*100:.2f}%")
    print(f"    质心位移 {np.mean(shifts):.2f} | Fisher 比值 {np.mean(fr):.2f}")

    (RAW / "mechanism_analysis.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n已写 raw/mechanism_analysis.json")


if __name__ == "__main__":
    main()
