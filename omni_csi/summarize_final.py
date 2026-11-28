# -*- coding: utf-8 -*-
"""汇总 results/eval_final 的关键结果，打印可直接贴进文档的表格。"""
import glob
import json
import os

D = r"F:\newwork\results\eval_final"


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


print("== in-domain full model TTA ==")
for ds in ["sw", "espfi", "losnlos", "3do"]:
    row = {}
    for tta in ["none", "recenter", "proto", "full", "bounded"]:
        p = os.path.join(D, f"indomain_{ds}_{tta}.json")
        if os.path.exists(p):
            row[tta] = round(load(p)["metrics"]["acc"] * 100, 1)
    print(ds, row)

print("\n== joint common4 TTA ==")
for ds in ["sw", "espfi", "losnlos"]:
    row = {}
    for tta in ["none", "proto", "bounded"]:
        p = os.path.join(D, f"joint_common4_{ds}_{tta}.json")
        if os.path.exists(p):
            row[tta] = round(load(p)["metrics"]["acc"] * 100, 1)
    print(ds, row)

print("\n== LODO common4 TTA ==")
for t in ["sw", "espfi", "losnlos"]:
    row = {}
    for tta in ["none", "proto", "bounded"]:
        p = os.path.join(D, f"lodo_common4_{t}_{tta}.json")
        if os.path.exists(p):
            row[tta] = round(load(p)["metrics"]["acc"] * 100, 1)
    print(t, row)

print("\n== threshold (fixed 0.5 / 0.6, conformal sup, unsup) ==")
for name in ["joint_common4_espfi_none", "joint_common4_sw_none",
             "lodo_common4_espfi_none", "lodo_common4_sw_none",
             "lodo_common4_losnlos_none", "indomain_espfi_threshold"]:
    p = os.path.join(D, name + ".json")
    if not os.path.exists(p):
        continue
    d = load(p)["threshold"]
    f5, f6 = d["fixed"]["0.5"], d["fixed"]["0.6"]
    cs, cu = d["conformal_sup"], d["conformal_unsup"]
    print(f"{name}: acc={load(p)['metrics']['acc']*100:.1f} | "
          f"fixed.5 cov={f5['coverage']*100:.1f} risk={f5['selective_risk']*100:.1f} | "
          f"sup cov={cs['coverage']*100 if cs['coverage'] else None} acc={cs['selective_acc']*100 if cs['selective_acc'] else None} | "
          f"unsup cov={cu['coverage']*100 if cu['coverage'] else None} acc={cu['selective_acc']*100 if cu['selective_acc'] else None}")

print("\n== few-shot ==")
for t in ["sw", "espfi", "losnlos"]:
    p = os.path.join(D, f"lodo_common4_{t}_fewshot.json")
    if not os.path.exists(p):
        continue
    d = load(p)["results"]
    print(t, {k: (round(v["acc_mean"] * 100, 1), round(v["f1_mean"], 3)) for k, v in d.items()})
