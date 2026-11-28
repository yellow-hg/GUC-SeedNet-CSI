# -*- coding: utf-8 -*-
"""Clean P03 K-shot calibration on a fixed query set (OmniCSI only).

Run is excluded: P03 has only 2 run segments, so K-shot calibration cannot
estimate a run class. Query = 8 empty + 8 walk + 6 sit = 22 segments.
Calibration pool = the remaining 43 segments (including the 2 run segments,
which are not used for fitting).
"""
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from omni_csi.data import load_corpus, make_input
from omni_csi.run_eval import load_model
from omni_csi.ontology import CLASSES

CKPT = "results/sw_p03/ckpt.pt"
OUT = Path("results/p03_clean_kshot.json")


def main():
    model, ckpt = load_model(CKPT, "cuda")
    c = load_corpus("p03")
    segs = list(ckpt["splits"]["p03"][2])
    seg2 = c.seg_to_idx()
    lab = c.seg_label()
    idx = np.concatenate([np.asarray(seg2[s]) for s in segs])
    X = c.X[idx]
    k = np.full(len(idx), c.k_real, np.int64)
    with torch.no_grad():
        inp = make_input(X, k, train=False, channels=4).cuda()
        out = model(inp)
        emb = out["embed"].cpu().numpy()
    z = np.stack([emb[seg2[s]].mean(0) for s in segs])

    # fixed query: 8 empty, 8 walk, 6 sit (run excluded)
    rng = np.random.default_rng(0)
    query, pool = [], []
    for cls, nq in [(0, 8), (1, 8), (8, 6)]:
        ids = [i for i, s in enumerate(segs) if lab[s] == cls]
        rng.shuffle(ids)
        query += ids[:nq]
        pool += ids[nq:]
    y = np.array([lab[segs[i]] for i in query])
    print("query", len(query), "pool", len(pool), "query classes", {CLASSES[c]: int((y == c).sum()) for c in np.unique(y)})

    res = {}
    for K in [1, 2, 5, 10]:
        accs = []
        for rep in range(50):
            r = np.random.default_rng(1000 + rep)
            cal = []
            for cls in [0, 1, 8]:
                ids = [i for i in pool if lab[segs[i]] == cls]
                if len(ids) < K:
                    break
                cal += list(r.choice(ids, K, replace=False))
            else:
                clf = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced")
                clf.fit(z[cal], [lab[segs[i]] for i in cal])
                pred = clf.predict(z[query])
                accs.append(float((pred == y).mean()))
        res[K] = {"acc_mean": float(np.mean(accs)), "acc_std": float(np.std(accs, ddof=1)),
                  "n_cal": 3 * K, "n_query": len(query)}
        print(K, res[K])
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", OUT)


if __name__ == "__main__":
    main()
