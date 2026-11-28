#!/usr/bin/env python3
"""按采集协议反推受试者编号，做留一受试者（LOSO）评估。

映射规则（用户口述的采集协议 + 登记表模板设计一致）：
  · 非跌倒类：30 段/位置/类 = 6 人 × 每人 5 段
      序号 001-005 → 人1；006-010 → 人2；…；026-030 → 人6
  · 跌倒类：60 段/位置 = 6 人 × 每人 10 段
      序号 001-010 → 人1；011-020 → 人2；…；051-060 → 人6

输出：raw/loso_own_corpus.json
"""
from __future__ import annotations
import glob, json, os, sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, r"F:\newwork\csi_firmware\tools")
sys.path.insert(0, r"F:\newwork\watchman_seed")

RAW = Path(r"F:\newwork\csi_firmware\tools\raw")
CACHE = RAW / "_loso_emb_cache.npz"

FALL = "fall"
PER_NONFALL, PER_FALL = 5, 10   # 每人每类段数


def subject_of(tag: str, idx: int) -> int:
    per = PER_FALL if tag == FALL else PER_NONFALL
    return (idx - 1) // per + 1


def collect():
    items = []
    for f in sorted(glob.glob(str(RAW / "p[12]_*.csv"))):
        base = os.path.basename(f)[:-4]
        parts = base.split("_")
        if len(parts) != 3:
            continue
        pos, tag, num = parts
        idx = int(num)
        items.append(dict(pos=pos, label=tag, idx=idx,
                          subj=subject_of(tag, idx), file=f))
    return items


def build_emb(items):
    if CACHE.exists():
        z = np.load(str(CACHE), allow_pickle=True)
        if len(z["emb"]) == len(items):
            print("  复用嵌入缓存")
            return z["emb"]
    from csi_io import load_csi_csv
    from seed_core import Watchman
    wm = Watchman(use_ensemble=False)
    WIN, STRIDE = 200, 100
    embs = []
    for i, it in enumerate(items):
        ts, rssi, amp, ph = load_csi_csv(it["file"])
        a = amp[::2]
        per_seg = []
        for s in range(0, max(1, len(a) - WIN), STRIDE):
            w = a[s:s + WIN]
            if len(w) != WIN:
                continue
            r = wm.predict(w)
            e = r.get("embedding")
            if e is not None:
                per_seg.append(np.asarray(e, np.float32))
        embs.append(np.stack(per_seg) if per_seg else np.zeros((1, 128), np.float32))
        if (i + 1) % 100 == 0:
            print(f"    {i+1}/{len(items)}", flush=True)
    return embs


def seg_matrix(embs):
    """每段取窗口嵌入均值作为段表示。"""
    return np.stack([e.mean(0) for e in embs])


def main():
    items = collect()
    print(f"共 {len(items)} 段")
    cnt = Counter((it["pos"], it["label"]) for it in items)
    print("  每位置每类段数:", dict(sorted(cnt.items())))
    sub = Counter(it["subj"] for it in items)
    print("  每人段数:", dict(sorted(sub.items())))

    if not CACHE.exists() or len(np.load(str(CACHE), allow_pickle=True)["emb"]) != len(items):
        embs = build_emb(items)
        np.savez_compressed(str(CACHE), emb=np.stack([e.mean(0) for e in embs]))
        print("  嵌入已缓存")
    else:
        X = np.load(str(CACHE), allow_pickle=True)["emb"]
        embs = None

    X = seg_matrix(embs) if embs is not None else np.load(str(CACHE), allow_pickle=True)["emb"]
    y = np.array([it["label"] for it in items])
    s = np.array([it["subj"] for it in items])
    pos = np.array([it["pos"] for it in items])

    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score

    classes = sorted(set(y))
    res = {"n_segments": len(items), "classes": classes,
           "subjects": sorted(set(s.tolist())), "folds": []}

    # ── LOSO ──
    for k in sorted(set(s.tolist())):
        tr, te = s != k, s == k
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
        clf = LogisticRegression(max_iter=2000, C=1.0).fit((X[tr] - mu) / sd, y[tr])
        pred = clf.predict((X[te] - mu) / sd)
        acc = accuracy_score(y[te], pred)
        f1 = f1_score(y[te], pred, average="macro", zero_division=0)
        res["folds"].append({"held_out_subject": int(k), "n_test": int(te.sum()),
                             "acc": round(float(acc), 4), "macro_f1": round(float(f1), 4)})
        print(f"  LOSO 折 人{k}: n={te.sum():>3}  acc={acc*100:5.1f}%  macroF1={f1:.3f}")

    accs = [f["acc"] for f in res["folds"]]
    f1s = [f["macro_f1"] for f in res["folds"]]
    res["loso_mean_acc"] = round(float(np.mean(accs)), 4)
    res["loso_std_acc"] = round(float(np.std(accs)), 4)
    res["loso_mean_f1"] = round(float(np.mean(f1s)), 4)
    res["loso_std_f1"] = round(float(np.std(f1s)), 4)

    # ── 对照：随机按段划分（同分布，会高估） ──
    rng = np.random.RandomState(0)
    idx = rng.permutation(len(X))
    n_tr = int(len(X) * 0.75)
    tr, te = idx[:n_tr], idx[n_tr:]
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
    clf = LogisticRegression(max_iter=2000, C=1.0).fit((X[tr] - mu) / sd, y[tr])
    pred = clf.predict((X[te] - mu) / sd)
    res["random_split_acc"] = round(float(accuracy_score(y[te], pred)), 4)
    res["random_split_f1"] = round(float(f1_score(y[te], pred, average="macro", zero_division=0)), 4)
    res["overestimate_points"] = round((res["random_split_acc"] - res["loso_mean_acc"]) * 100, 2)

    print(f"\n  LOSO 均值: {res['loso_mean_acc']*100:.2f}% ± {res['loso_std_acc']*100:.2f}%")
    print(f"  随机划分（对照）: {res['random_split_acc']*100:.2f}%")
    print(f"  高估: {res['overestimate_points']:.1f} 个百分点")

    # ── 跨位置（P1→P2，P2→P1），用段均值与 LOSO 同协议对照 ──
    for a, b in (("p1", "p2"), ("p2", "p1")):
        tr, te = pos == a, pos == b
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
        clf = LogisticRegression(max_iter=2000, C=1.0).fit((X[tr] - mu) / sd, y[tr])
        pred = clf.predict((X[te] - mu) / sd)
        acc = accuracy_score(y[te], pred)
        res[f"cross_position_{a}_to_{b}"] = round(float(acc), 4)
        print(f"  跨位置 {a.upper()}→{b.upper()}: {acc*100:.2f}%")

    out = RAW / "loso_own_corpus.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已写 {out}")


if __name__ == "__main__":
    main()
