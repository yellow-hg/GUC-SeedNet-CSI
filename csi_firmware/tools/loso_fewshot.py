#!/usr/bin/env python3
"""LOSO + 少样本校准：留出一人后，给他 K 段/类标注，看能恢复多少。

每受试者每类的可用段数（两位置合计）：
  非跌倒类 5×2 = 10 段；跌倒 10×2 = 20 段
故 K ∈ {1,2,3,5} 可行。

输出：raw/loso_fewshot.json
"""
from __future__ import annotations
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

RAW = Path(r"F:\newwork\csi_firmware\tools\raw")
CACHE = RAW / "_loso_emb_cache.npz"

# 复用 LOSO 脚本的映射与缓存
import subprocess, sys
sys.path.insert(0, r"F:\newwork\csi_firmware\tools")
import importlib
mod = importlib.import_module("loso_own_corpus")

items = mod.collect()
X = np.load(str(CACHE), allow_pickle=True)["emb"]
y = np.array([it["label"] for it in items])
s = np.array([it["subj"] for it in items])
print(f"段数 {len(X)} | 受试者 {sorted(set(s.tolist()))}")

KS = [1, 2, 3, 5, 6, 8]
REPEATS = 3
rng_global = np.random.RandomState(0)

def fit_eval(tr_idx, te_idx):
    mu, sd = X[tr_idx].mean(0), X[tr_idx].std(0) + 1e-8
    clf = LogisticRegression(max_iter=2000, C=1.0).fit((X[tr_idx] - mu) / sd, y[tr_idx])
    pred = clf.predict((X[te_idx] - mu) / sd)
    return accuracy_score(y[te_idx], pred), f1_score(y[te_idx], pred, average="macro", zero_division=0)

res = {"K": {}, "protocol": "LOSO + K segments per class from the held-out subject", "folds": {}}

for k in sorted(set(s.tolist())):
    tr_base = np.where(s != k)[0]
    te_subj = np.where(s == k)[0]
    # 零适配
    acc0, f0 = fit_eval(tr_base, te_subj)
    res["folds"][k] = {"zero_shot": round(float(acc0), 4), "n_test": int(len(te_subj))}
    print(f"受试者 {k}: 零适配 {acc0*100:.1f}%")

    # 按类分组（受试者 k 内部）
    by_cls = defaultdict(list)
    for i in te_subj:
        by_cls[y[i]].append(i)

    for K in KS:
        # 该受试者每类都要够 K 段
        if any(len(v) < K + 2 for v in by_cls.values()):
            continue
        accs, f1s = [], []
        for rep in range(REPEATS):
            rng = np.random.RandomState(1000 * k + 10 * K + rep)
            adapt, test = [], []
            for c, idxs in by_cls.items():
                perm = rng.permutation(len(idxs))
                adapt += [idxs[j] for j in perm[:K]]
                test += [idxs[j] for j in perm[K:]]
            tr = np.concatenate([tr_base, np.array(adapt)])
            acc, f1 = fit_eval(tr, np.array(test))
            accs.append(acc); f1s.append(f1)
        res["K"].setdefault(K, []).append({
            "subject": int(k), "acc_mean": round(float(np.mean(accs)), 4),
            "acc_std": round(float(np.std(accs)), 4),
            "f1_mean": round(float(np.mean(f1s)), 4),
        })
        print(f"  K={K}: {np.mean(accs)*100:.1f}% ± {np.std(accs)*100:.1f}%")

# 汇总
summary = {}
for K, rows in res["K"].items():
    m = np.mean([r["acc_mean"] for r in rows])
    sd = np.mean([r["acc_std"] for r in rows])
    summary[K] = {"acc_mean": round(float(m), 4), "acc_std": round(float(sd), 4),
                  "n_folds": len(rows)}
res["summary"] = summary
zs = float(np.mean([v["zero_shot"] for v in res["folds"].values()]))
res["zero_shot_mean"] = round(zs, 4)

print("\n=== 汇总 ===")
print(f"  零适配: {zs*100:.2f}%")
for K in sorted(summary):
    r = summary[K]
    print(f"  K={K}: {r['acc_mean']*100:.2f}% ± {r['acc_std']*100:.2f}%  (+{(r['acc_mean']-zs)*100:.1f})")

out = RAW / "loso_fewshot.json"
out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"\n已写 {out}")
