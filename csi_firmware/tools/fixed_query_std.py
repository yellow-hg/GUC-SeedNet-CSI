#!/usr/bin/env python3
"""重算固定查询集五次抽样均值与标准差（与发布基准同流程）。"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

RAW = Path(r"F:\newwork\csi_firmware\tools\raw")
FIXED4 = ["无人", "坐着", "行走", "跑步"]

z = np.load(str(RAW / "_paper_emb_cache.npz"), allow_pickle=True)
E, y, seg = z["emb"], z["y"], z["seg"]
dom = np.array([s.split("|")[0] for s in seg])
src, tgt = np.isin(dom, ["P1", "P2"]), dom == "P03"
te = np.where(tgt)[0]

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

def run(K):
    accs, f1s = [], []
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
        mu, sd = Et.mean(0), Et.std(0) + 1e-8
        clf = LogisticRegression(max_iter=2000, C=1.0).fit((Et - mu) / sd, yt)
        idx = [i for i in te if seg[i] in q]
        rs = []
        for s in {seg[i] for i in idx}:
            ii = [i for i in idx if seg[i] == s]
            P = clf.predict_proba((E[ii] - mu) / sd).sum(0)
            rs.append((y[ii[0]], clf.classes_[int(np.argmax(P))]))
        pred = [r[1] for r in rs]; true = [r[0] for r in rs]
        accs.append(np.mean([p == t for p, t in zip(pred, true)]) * 100)
        f1s.append(f1_score(true, pred, average="macro", labels=FIXED4, zero_division=0))
    return (round(float(np.mean(accs)), 2), round(float(np.std(accs, ddof=1)), 2),
            round(float(np.mean(f1s)), 3), round(float(np.std(f1s, ddof=1)), 3))

out = {}
print(f"{'K':>2} {'acc':>8} {'sd':>7} {'F1':>7} {'sd':>7}")
for K in (0, 1, 2, 3, 5):
    a, asd, f, fsd = run(K)
    out[str(K)] = {"acc": a, "acc_sd": asd, "macro_f1": f, "macro_f1_sd": fsd}
    print(f"{K:>2} {a:>7.2f}% {asd:>6.2f} {f:>7.3f} {fsd:>6.3f}")
(RAW / "fixed_query_std.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print("已写 fixed_query_std.json")
