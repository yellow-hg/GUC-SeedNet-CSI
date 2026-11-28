#!/usr/bin/env python3
"""出唯一权威的逐段预测表 + 逐类 F1（标签固定为 P03 实际四类）。
所有正文数字从此表生成，解决 46/47、12/11 的分歧。
"""
from __future__ import annotations
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

RAW = Path(r"F:\newwork\csi_firmware\tools\raw")
FIXED = ["无人", "坐着", "行走", "跑步"]


def load():
    z = np.load(str(RAW / "_paper_emb_cache.npz"), allow_pickle=True)
    return z["emb"], z["y"], z["seg"]


def seg_table(clf, mu, sd, E, seg, y, keep_idx):
    by = defaultdict(list)
    for i in keep_idx:
        by[seg[i]].append(i)
    rows = []
    for s, idx in by.items():
        P = clf.predict_proba((E[idx] - mu) / sd).sum(0)
        pred = clf.classes_[int(np.argmax(P))]
        rows.append(dict(seg_id=str(s), true=str(y[idx[0]]), pred=str(pred), n_windows=len(idx)))
    return rows


def main():
    emb, y, seg = load()
    dom = np.array([s.split("|")[0] for s in seg])
    src = np.isin(dom, ["P1", "P2"])
    tgt = dom == "P03"
    E_s, y_s = emb[src], y[src]
    te_idx = np.where(tgt)[0]

    # 固定查询集（与 review_response_experiments.py 同策略：每类一半）
    by_class = defaultdict(list)
    seen = set()
    for i in te_idx:
        if seg[i] in seen:
            continue
        seen.add(seg[i]); by_class[y[i]].append(seg[i])
    rng = np.random.RandomState(0)
    query, pool = [], []
    for c, lst in by_class.items():
        lst = sorted(lst); rng.shuffle(lst)
        n_q = max(1, len(lst) // 2)
        query += lst[:n_q]; pool += lst[n_q:]
    q_set = set(query)

    mu, sd = E_s.mean(0), E_s.std(0) + 1e-8
    clf = LogisticRegression(max_iter=2000, C=1.0).fit((E_s - mu) / sd, y_s)

    # ── 全部 65 段 ──
    rows = seg_table(clf, mu, sd, emb, seg, y, te_idx)
    n = len(rows)
    correct = sum(r["true"] == r["pred"] for r in rows)
    fall = sum(r["pred"] == "跌倒" for r in rows)
    print(f"【全部 {n} 段】判对 {correct} ({correct/n*100:.2f}%)  判成跌倒 {fall} ({fall/n*100:.2f}%)")
    per = defaultdict(lambda: [0, 0])
    for r in rows:
        per[r["true"]][1] += 1
        if r["true"] == r["pred"]:
            per[r["true"]][0] += 1
    print("  逐类:", {k: f"{v[0]}/{v[1]}" for k, v in sorted(per.items())})

    (RAW / "per_segment_predictions.json").write_text(
        json.dumps({"note": "canonical per-segment predictions; all paper numbers derive from this",
                    "n_segments": n, "n_correct": correct, "n_predicted_fall": fall,
                    "query_set": sorted(q_set), "rows": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8")

    # ── 固定查询集：逐类 F1（标签固定四类）──
    q_idx = [i for i in te_idx if seg[i] in q_set]
    def eval_query(K):
        accs, f_mac, f_cls = [], [], defaultdict(list)
        for rep in range(5):
            r2 = np.random.RandomState(100 + rep)
            pl = list(pool); r2.shuffle(pl)
            add = []
            if K > 0:
                for c in FIXED:
                    cand = [s for s in pl if any(y[i] == c and seg[i] == s for i in te_idx)]
                    take = cand[:min(K, len(cand))]
                    for s in take:
                        add += [i for i in te_idx if seg[i] == s]
            Et, yt = E_s, y_s
            if add:
                Et = np.vstack([E_s, emb[add]]); yt = np.concatenate([y_s, y[add]])
            mu2, sd2 = Et.mean(0), Et.std(0) + 1e-8
            c2 = LogisticRegression(max_iter=2000, C=1.0).fit((Et - mu2) / sd2, yt)
            rs = seg_table(c2, mu2, sd2, emb, seg, y, q_idx)
            pred = [r["pred"] for r in rs]; true = [r["true"] for r in rs]
            accs.append(accuracy_score(true, pred))
            f_mac.append(f1_score(true, pred, average="macro", labels=FIXED, zero_division=0))
            for c in FIXED:
                f_cls[c].append(f1_score(true, pred, average="macro", labels=[c], zero_division=0))
        return (float(np.mean(accs)), float(np.mean(f_mac)),
                {c: round(float(np.mean(v)), 3) for c, v in f_cls.items()})

    out = {"query_segments": len(q_set), "labels_fixed": FIXED, "K": {}}
    print(f"\n【固定查询集 {len(q_set)} 段，标签固定四类】")
    print(f"{'K':>2} {'acc':>7} {'macroF1':>8}   逐类 F1")
    for K in (0, 1, 2, 3, 5):
        a, f, d = eval_query(K)
        out["K"][str(K)] = {"acc": round(a, 4), "macro_f1_fixed": round(f, 4), "per_class_f1": d}
        print(f"{K:>2} {a*100:>6.2f}% {f:>8.3f}   {d}")
    (RAW / "fixed_query_perclass.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已写 per_segment_predictions.json / fixed_query_perclass.json")


if __name__ == "__main__":
    main()
