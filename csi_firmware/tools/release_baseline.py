#!/usr/bin/env python3
"""发布基准：用当前缓存重拟合分类头，固化权重/标准化参数，并一次性重算全部指标。

产出：
  raw/release_head.npz          分类头 coef/intercept、标准化 mu/sd、类别顺序
  raw/release_results.json      全部论文数字 + 环境指纹
  raw/per_segment_predictions.json（覆盖为发布基准）
"""
from __future__ import annotations

import hashlib
import json
import platform
from collections import defaultdict
from pathlib import Path

import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

RAW = Path(r"F:\newwork\csi_firmware\tools\raw")
CACHE = RAW / "_paper_emb_cache.npz"
FIXED4 = ["无人", "坐着", "行走", "跑步"]


def main():
    z = np.load(str(CACHE), allow_pickle=True)
    E, y, seg = z["emb"], z["y"], z["seg"]
    dom = np.array([s.split("|")[0] for s in seg])
    src, tgt = np.isin(dom, ["P1", "P2"]), dom == "P03"

    mu, sd = E[src].mean(0), E[src].std(0) + 1e-8
    clf = LogisticRegression(max_iter=2000, C=1.0).fit((E[src] - mu) / sd, y[src])
    print(f"分类头已拟合：{clf.coef_.shape}, classes={list(clf.classes_)}")

    np.savez(RAW / "release_head.npz", coef=clf.coef_, intercept=clf.intercept_,
             classes=np.array(clf.classes_), mu=mu, sd=sd)

    # ── 段级（全部 65）──
    te = np.where(tgt)[0]
    by = defaultdict(list)
    for i in te:
        by[seg[i]].append(i)
    rows, win_conf = [], defaultdict(lambda: defaultdict(int))
    for s, idx in by.items():
        P = clf.predict_proba((E[idx] - mu) / sd).sum(0)
        pred, true = clf.classes_[int(np.argmax(P))], y[idx[0]]
        rows.append({"seg_id": str(s), "true": str(true), "pred": str(pred),
                     "n_windows": len(idx), "file": str(s).split("|")[-1]})
        for i in idx:
            win_conf[str(y[i])][str(clf.classes_[int(np.argmax(clf.predict_proba(((E[i]-mu)/sd)[None])[0]))])] += 1

    n = len(rows)
    correct = sum(r["true"] == r["pred"] for r in rows)
    nfall = sum(r["pred"] == "跌倒" for r in rows)
    per = defaultdict(lambda: [0, 0])
    for r in rows:
        per[r["true"]][1] += 1
        per[r["true"]][0] += int(r["true"] == r["pred"])
    print(f"[段级 65] 判对 {correct} ({correct/n*100:.2f}%) | 判成跌倒 {nfall} ({nfall/n*100:.2f}%)")
    print("  逐类:", {k: f"{v[0]}/{v[1]}" for k, v in sorted(per.items())})

    # ── 窗级 ──
    tot_w = sum(sum(v.values()) for v in win_conf.values())
    fall_w = sum(v["跌倒"] for v in win_conf.values())
    print(f"[窗级] {tot_w} 窗, 判为跌倒 {fall_w} ({fall_w/tot_w*100:.2f}%)")
    print("  窗级混淆:", {k: dict(v) for k, v in sorted(win_conf.items())})

    # ── 固定查询集 ──
    seen, byc = set(), defaultdict(list)
    for i in te:
        if seg[i] in seen:
            continue
        seen.add(seg[i]); byc[y[i]].append(seg[i])
    rng = np.random.RandomState(0)
    query, pool = [], []
    for c, lst in byc.items():
        lst = sorted(lst); rng.shuffle(lst)
        k = max(1, len(lst) // 2)
        query += lst[:k]; pool += lst[k:]
    q = set(query)

    def eval_k(K, qset):
        accs, fm, cls = [], [], defaultdict(list)
        for rep in range(5):
            r2 = np.random.RandomState(100 + rep)
            pl = list(pool); r2.shuffle(pl)
            add = []
            if K > 0:
                for c in FIXED4:
                    cand = [s for s in pl if any(y[i] == c and seg[i] == s for i in te)]
                    for s in cand[:min(K, len(cand))]:
                        add += [i for i in te if seg[i] == s]
            Et, yt = E[src], y[src]
            if add:
                Et = np.vstack([E[src], E[add]]); yt = np.concatenate([y[src], y[add]])
            m2, s2 = Et.mean(0), Et.std(0) + 1e-8
            c2 = LogisticRegression(max_iter=2000, C=1.0).fit((Et - m2) / s2, yt)
            idx = [i for i in te if seg[i] in qset]
            rs = []
            for s in {seg[i] for i in idx}:
                ii = [i for i in idx if seg[i] == s]
                P = c2.predict_proba((E[ii] - m2) / s2).sum(0)
                rs.append((y[ii[0]], c2.classes_[int(np.argmax(P))]))
            pred = [r[1] for r in rs]; true = [r[0] for r in rs]
            accs.append(float(np.mean([p == t for p, t in zip(pred, true)])))
            fm.append(f1_score(true, pred, average="macro", labels=FIXED4, zero_division=0))
            for c in FIXED4:
                cls[c].append(f1_score(true, pred, average="macro", labels=[c], zero_division=0))
        return round(float(np.mean(accs)) * 100, 2), round(float(np.mean(fm)), 3), {c: round(float(np.mean(v)), 3) for c, v in cls.items()}

    fixed = {}
    print(f"\n[固定查询集 {len(q)} 段]")
    for K in (0, 1, 2, 3, 5):
        a, f, d = eval_k(K, q)
        fixed[str(K)] = {"acc": a, "macro_f1": f, "per_class_f1": d}
        print(f"  K={K}: {a:.2f}% / {f:.3f}  {d}")

    # ── 敏感性：排除 stand ──
    stand = [s for s in q if str(s).split("|")[-1].endswith("stand") or "stand" in str(s)]
    q29 = {s for s in q if s not in stand}
    sens = {}
    if stand:
        print(f"\n[敏感性] 查询集中 stand 段 {len(stand)} 个，排除后 {len(q29)} 段")
        for K in (0, 5):
            a, f, d = eval_k(K, q29)
            sens[str(K)] = {"acc": a, "macro_f1": f, "per_class_f1": d}
            print(f"  K={K}: {a:.2f}% / {f:.3f}  {d}")

    meta = {
        "generated_by": "release_baseline.py",
        "cache_sha256": hashlib.sha256(CACHE.read_bytes()).hexdigest()[:16],
        "python": platform.python_version(), "sklearn": sklearn.__version__,
        "numpy": np.__version__, "cache_shape": list(E.shape),
        "segment_level": {"n": n, "correct": correct, "predicted_fall": nfall,
                          "per_class": {k: v for k, v in sorted(per.items())}},
        "window_level": {"n": tot_w, "predicted_fall": fall_w,
                         "confusion": {k: dict(v) for k, v in sorted(win_conf.items())}},
        "fixed_query": {"n_query": len(q), "K": fixed},
        "sensitivity_no_stand": {"n_query": len(q29), "K": sens},
        "rows": rows,
    }
    (RAW / "release_results.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (RAW / "per_segment_predictions.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已写 release_head.npz / release_results.json / per_segment_predictions.json")
    print(f"缓存哈希 {meta['cache_sha256']} | sklearn {sklearn.__version__} | numpy {np.__version__}")


if __name__ == "__main__":
    main()
