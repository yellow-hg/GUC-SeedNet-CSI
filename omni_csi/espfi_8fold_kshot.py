# -*- coding: utf-8 -*-
"""ESP-Fi 8-fold LOSO K-shot calibration on a fixed query set per fold."""
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from omni_csi.data import load_corpus, make_input
from omni_csi.run_eval import load_model

OUT = Path("results/espfi_8fold_kshot.json")


def fold(subj):
    path = f"results/espfi_loso{subj}/ckpt.pt"
    if not Path(path).exists():
        return None
    model, ckpt = load_model(path, "cuda")
    c = load_corpus("espfi")
    segs = list(ckpt["splits"]["espfi"][2])
    seg2 = c.seg_to_idx()
    lab = c.seg_label()
    idx = np.concatenate([np.asarray(seg2[s]) for s in segs])
    X = c.X[idx]
    k = np.full(len(idx), c.k_real, np.int64)
    with torch.no_grad():
        out = model(make_input(X, k, train=False, channels=4).cuda())
        emb = out["embed"].cpu().numpy()
        logits = out["logits"]
    local = {}
    pos = 0
    for s in segs:
        n = len(seg2[s])
        local[s] = np.arange(pos, pos + n)
        pos += n
    z = np.stack([emb[local[s]].mean(0) for s in segs])
    y = np.array([lab[s] for s in segs])
    # zero-shot on the same query
    pred = torch.stack([logits[local[s]].mean(0).argmax() for s in segs]).cpu().numpy()

    # fixed query: 5 per class
    rng = np.random.default_rng(subj)
    query, pool = [], []
    for cls in sorted(set(y.tolist())):
        ids = [i for i, yy in enumerate(y) if yy == cls]
        rng.shuffle(ids)
        query += ids[:5]
        pool += ids[5:]
    qy = y[query]
    qp = pred[query]
    zero = float((qp == qy).mean())

    res = {"subject": subj, "n_query": len(query), "n_pool": len(pool),
           "zero_shot": zero, "k": {}}
    for K in [5, 10]:
        accs = []
        for rep in range(20):
            r = np.random.default_rng(subj * 100 + rep)
            cal = []
            for cls in sorted(set(y.tolist())):
                ids = [i for i in pool if y[i] == cls]
                cal += list(r.choice(ids, K, replace=False))
            clf = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced")
            clf.fit(z[cal], y[cal])
            accs.append(float((clf.predict(z[query]) == qy).mean()))
        res["k"][K] = {"mean": float(np.mean(accs)), "std": float(np.std(accs, ddof=1))}
    return res


def main():
    rows = []
    for subj in range(1, 9):
        r = fold(subj)
        if r:
            rows.append(r)
            print(r)
    OUT.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    for K in [5, 10]:
        vals = [r["k"][K]["mean"] for r in rows]
        print(f"K={K} mean={np.mean(vals):.2f} std={np.std(vals, ddof=1):.2f} n={len(vals)}")
    print("saved", OUT)


if __name__ == "__main__":
    main()
