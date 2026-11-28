# -*- coding: utf-8 -*-
"""汇总 results/ 下的 test_metrics.json 与 eval_lodo/*.json 为 CSV/Markdown。"""
import glob
import json
import os
import csv

ROOT = r"F:\newwork\results"
rows = []

# 训练 run 的测试指标
for p in sorted(glob.glob(os.path.join(ROOT, "*", "test_metrics.json"))):
    run = os.path.basename(os.path.dirname(p))
    try:
        d = json.load(open(p, encoding="utf-8"))
    except Exception as e:
        print("skip", p, e)
        continue
    for ds, m in d.get("test", {}).items():
        rows.append({"source": run, "dataset": ds, "tta": "none", "common4": False,
                     "n_seg": m.get("n_seg"), "acc": m.get("acc"),
                     "macro_f1": m.get("macro_f1"), "fall_f1": m.get("fall_f1"),
                     "drift": None, "gated": None})

# 评测 JSON
for p in sorted(glob.glob(os.path.join(ROOT, "eval_lodo", "*.json"))):
    name = os.path.splitext(os.path.basename(p))[0]
    d = json.load(open(p, encoding="utf-8"))
    m = d.get("metrics", {})
    rows.append({"source": name, "dataset": d.get("dataset"), "tta": d.get("tta"),
                 "common4": d.get("common4"), "n_seg": m.get("n_seg"),
                 "acc": m.get("acc"), "macro_f1": m.get("macro_f1"),
                 "fall_f1": m.get("fall_f1"),
                 "drift": d.get("tta_drift_mean"), "gated": d.get("tta_gated_frac")})

out_csv = os.path.join(ROOT, "summary.csv")
keys = ["source", "dataset", "tta", "common4", "n_seg", "acc", "macro_f1", "fall_f1", "drift", "gated"]
with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader()
    for r in rows:
        w.writerow({k: r.get(k) for k in keys})

print(f"rows={len(rows)} -> {out_csv}")
for r in rows:
    acc = r["acc"]
    print(f"{r['source']:<28s} {str(r['dataset']):<8s} tta={str(r['tta']):<8s} "
          f"common4={str(r['common4']):<5s} acc={acc if acc is None else round(acc,4)}")
