# -*- coding: utf-8 -*-
"""计算各数据集测试/验证集的多数类基线（段级）。"""
import json, os
from collections import Counter
import numpy as np
from omni_csi.data import load_corpus

OUT = {}
for run in ["indomain_erm", "indomain_v2"]:
    p = os.path.join(r"F:\newwork\results", run, "test_metrics.json")
    if not os.path.exists(p):
        continue
    d = json.load(open(p, encoding="utf-8"))
    for name, m in d["test"].items():
        c = load_corpus(name)
        ck = __import__("torch").load(os.path.join(r"F:\newwork\results", run, "ckpt.pt"),
                                      map_location="cpu", weights_only=False)
        segs = ck["splits"][name][2]
        lab = c.seg_label()
        cnt = Counter(lab[s] for s in segs)
        maj = cnt.most_common(1)[0][1] / len(segs)
        OUT.setdefault(name, {})[run] = {"n_seg": len(segs), "majority_acc": maj,
                                         "counts": dict(cnt)}
with open(r"F:\newwork\results\majority_baseline.json", "w", encoding="utf-8") as f:
    json.dump(OUT, f, ensure_ascii=False, indent=2)
print(json.dumps(OUT, ensure_ascii=False, indent=2))
