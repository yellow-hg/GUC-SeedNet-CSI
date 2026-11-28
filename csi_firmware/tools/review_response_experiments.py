#!/usr/bin/env python3
"""回应 Codex 评审的两项决定性实验。

实验 A：固定查询集——零样本与各 K 校准在**完全相同的测试段**上评估。
实验 B：共有类对照——只用 P03 与源域共有的类，比较
        (i) 全 8 类源域头  (ii) 仅 3 共有类训练的头
        以分离"源域缺类"与"共有类迁移失效"两种贡献。
"""
from __future__ import annotations
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

RAW = Path(r"F:\newwork\csi_firmware\tools\raw")
CLASSES8 = ["无人", "行走", "跑步", "转身", "跳跃", "挥手", "蹲下", "跌倒"]
SHARED = ["无人", "行走", "跑步"]
KS = [1, 2, 3, 5]
REPEATS = 5


def load():
    z = np.load(str(RAW / "_paper_emb_cache.npz"), allow_pickle=True)
    emb, y, seg = z["emb"], z["y"], z["seg"]
    dom = np.array([s.split("|")[0] for s in seg])
    src = np.isin(dom, ["P1", "P2"])
    tgt = dom == "P03"
    return emb, y, seg, src, tgt


def seg_aggregate(emb_idx, P, classes):
    """按段取概率和，返回段级预测与真实标签。"""
    by = defaultdict(list)
    for i, s in enumerate(emb_idx["seg"]):
        by[s].append(i)
    pred, true = [], []
    for s, idx in by.items():
        pred.append(classes[int(np.argmax(P[idx].sum(0)))])
        true.append(emb_idx["y"][idx[0]])
    return pred, true


def main():
    emb, y, seg, src, tgt = load()
    E_s, y_s = emb[src], y[src]
    E_t, y_t, seg_t = emb[tgt], y[tgt], seg[tgt]

    # ── P03 段清单 ──
    segs = defaultdict(list)
    for i, s in enumerate(seg_t):
        segs[s].append(i)
    seg_label = {s: y_t[ix[0]] for s, ix in segs.items()}
    by_class = defaultdict(list)
    for s, lab in seg_label.items():
        by_class[lab].append(s)
    print("P03 段数:", {k: len(v) for k, v in by_class.items()})

    # ── 固定查询集：每类取一半（向上取整）作为 query，其余作校准池 ──
    rng = np.random.RandomState(0)
    query, pool = [], []
    for c, lst in by_class.items():
        lst = sorted(lst)
        rng.shuffle(lst)
        n_q = max(1, len(lst) // 2)
        query += lst[:n_q]
        pool += lst[n_q:]
    q_set = set(query)
    print(f"固定查询集 {len(query)} 段，校准池 {len(pool)} 段")

    # ── 实验 A：同一查询集上的零样本与各 K ──
    def eval_on_query(train_E, train_y, K=0, pool_labels=None):
        if K > 0:
            add_s = []
            for c in SHARED + ["坐着"]:
                cand = [s for s in pool_labels if seg_label[s] == c]
                if not cand:
                    continue
                take = min(K, len(cand))
                for s in cand[:take]:
                    add_s += segs[s]
            if add_s:
                train_E = np.vstack([train_E, E_t[add_s]])
                train_y = np.concatenate([train_y, y_t[add_s]])
        mu, sd = train_E.mean(0), train_E.std(0) + 1e-8
        clf = LogisticRegression(max_iter=2000, C=1.0).fit((train_E - mu) / sd, train_y)
        cls = list(clf.classes_)
        qi = [i for s in query for i in segs[s]]
        return clf, mu, sd, cls, qi

    res = {"query_segments": len(query), "pool_segments": len(pool),
           "query_per_class": {c: sum(1 for s in query if seg_label[s] == c) for c in by_class},
           "protocol": "fixed query set; calibration draws from a disjoint pool",
           "A_fixed_query": {}, "B_shared_class": {}}

    for K in [0] + KS:
        accs, f1s = [], []
        for rep in range(REPEATS):
            rng2 = np.random.RandomState(100 + rep)
            pl = list(pool); rng2.shuffle(pl)
            clf, mu, sd, cls, qi = eval_on_query(E_s, y_s, K, pl)
            P = clf.predict_proba((E_t[qi] - mu) / sd)
            sub = {"seg": [seg_t[i] for i in qi], "y": [y_t[i] for i in qi]}
            pred, true = seg_aggregate(sub, P, cls)
            accs.append(accuracy_score(true, pred))
            f1s.append(f1_score(true, pred, average="macro", zero_division=0))
        res["A_fixed_query"][f"K{K}"] = {"acc": round(float(np.mean(accs)), 4),
                                         "std": round(float(np.std(accs)), 4),
                                         "macro_f1": round(float(np.mean(f1s)), 4)}
        print(f"  K={K}: acc {np.mean(accs)*100:5.2f}%  macroF1 {np.mean(f1s):.3f}")

    # ── 实验 B：共有类对照 ──
    q_shared = [s for s in query if seg_label[s] in SHARED]
    print(f"\n共有类查询段: {len(q_shared)}（{ {c: sum(1 for s in q_shared if seg_label[s]==c) for c in SHARED} }）")
    for tag, keep in (("source_all8", CLASSES8), ("source_shared3", SHARED)):
        m = np.isin(y_s, keep)
        mu, sd = E_s[m].mean(0), E_s[m].std(0) + 1e-8
        clf = LogisticRegression(max_iter=2000, C=1.0).fit((E_s[m] - mu) / sd, y_s[m])
        cls = list(clf.classes_)
        qi = [i for s in q_shared for i in segs[s]]
        P = clf.predict_proba((E_t[qi] - mu) / sd)
        sub = {"seg": [seg_t[i] for i in qi], "y": [y_t[i] for i in qi]}
        pred, true = seg_aggregate(sub, P, cls)
        acc = accuracy_score(true, pred)
        conf = defaultdict(int)
        for p_, t_ in zip(pred, true):
            if p_ != t_:
                conf[f"{t_}→{p_}"] += 1
        res["B_shared_class"][tag] = {"acc": round(float(acc), 4),
                                      "n": len(true),
                                      "correct": int(sum(p_ == t_ for p_, t_ in zip(pred, true))),
                                      "confusions": dict(sorted(conf.items(), key=lambda x: -x[1])[:5])}
        print(f"  {tag:<16} acc {acc*100:5.2f}%  ({sum(p_==t_ for p_,t_ in zip(pred,true))}/{len(true)})")
        print(f"      主要混淆: {dict(sorted(conf.items(), key=lambda x: -x[1])[:4])}")

    (RAW / "review_fixed_query_and_shared.py.json").write_text("", encoding="utf-8")
    out = RAW / "review_response_experiments.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已写 {out}")


if __name__ == "__main__":
    main()
