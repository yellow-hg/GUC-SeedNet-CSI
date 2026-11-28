#!/usr/bin/env python3
"""为改写后的论文重算段级账：
  · P03 各真实类的段数 / 判对数 / 判成跌倒数
  · 源域头可实施的常数基线（只能输出源域 8 类）
  · 多数类基线（段级分母）
全部以**段**为单位，分母统一 65。
"""
from __future__ import annotations
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

RAW = Path(r"F:\newwork\csi_firmware\tools\raw")


def main():
    z = np.load(str(RAW / "_paper_emb_cache.npz"), allow_pickle=True)
    emb, y, seg = z["emb"], z["y"], z["seg"]
    dom = np.array([s.split("|")[0] for s in seg])
    src = np.isin(dom, ["P1", "P2"])
    tgt = dom == "P03"
    E_s, y_s = emb[src], y[src]

    mu, sd = E_s.mean(0), E_s.std(0) + 1e-8
    clf = LogisticRegression(max_iter=2000, C=1.0).fit((E_s - mu) / sd, y_s)
    cls = list(clf.classes_)

    # 段级聚合
    by = defaultdict(list)
    for i, s in enumerate(seg):
        if tgt[i]:
            by[s].append(i)
    rows = []
    for s, idx in by.items():
        P = clf.predict_proba((emb[idx] - mu) / sd).sum(0)
        rows.append(dict(seg=s, true=str(y[idx[0]]), pred=cls[int(np.argmax(P))],
                         n_win=len(idx)))
    print(f"P03 段数 {len(rows)}")
    n = len(rows)
    correct = sum(1 for r in rows if r["true"] == r["pred"])
    as_fall = sum(1 for r in rows if r["pred"] == "跌倒")
    print(f"  判对 {correct}/{n} = {correct/n*100:.2f}%")
    print(f"  判成跌倒 {as_fall}/{n} = {as_fall/n*100:.2f}%")

    print("\n=== 逐类（段级）===")
    per = {}
    for c in sorted(set(r["true"] for r in rows)):
        sub = [r for r in rows if r["true"] == c]
        ok = sum(1 for r in sub if r["pred"] == c)
        fa = sum(1 for r in sub if r["pred"] == "跌倒")
        per[c] = {"n": len(sub), "correct": ok, "pred_fall": fa,
                  "recall": round(ok / len(sub), 3)}
        print(f"  {c:<4} n={len(sub):>3} 判对={ok:>3} 判成跌倒={fa:>3} 召回={ok/len(sub)*100:5.1f}%")

    # 基线
    counts = Counter(r["true"] for r in rows)
    maj_class, maj_n = counts.most_common(1)[0]
    print(f"\n=== 段级基线（分母 {n}）===")
    print(f"  多数类基线（总答 {maj_class}）: {maj_n}/{n} = {maj_n/n*100:.2f}%")
    can_out = [c for c in cls if c in counts]
    best = max(((c, counts[c]) for c in can_out), key=lambda x: x[1])
    print(f"  源域头可实施的常数预测（总答 {best[0]}，源域有该类）: {best[1]}/{n} = {best[1]/n*100:.2f}%")
    print(f"  源域头允许输出 {len(cls)} 类，其中 P03 出现 {len(can_out)} 类")

    out = {"n_segments": n, "correct": correct, "predicted_fall": as_fall,
           "acc": round(correct / n, 4), "fall_rate": round(as_fall / n, 4),
           "per_class": per,
           "majority_baseline": {"class": maj_class, "n": maj_n, "rate": round(maj_n / n, 4)},
           "source_constant_baseline": {"class": best[0], "n": best[1], "rate": round(best[1] / n, 4)},
           "source_output_classes": cls,
           "classes_present_in_p03": sorted(counts)}
    (RAW / "segment_level_account.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已写 {RAW/'segment_level_account.json'}")


if __name__ == "__main__":
    main()
