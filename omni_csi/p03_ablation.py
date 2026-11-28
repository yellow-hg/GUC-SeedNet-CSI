# -*- coding: utf-8 -*-
"""P03 输出空间消融：同一 sw_p03 checkpoint，改变推理时允许的类集合。

回答：61.5% 是"模型变强了"，还是"标签空间掩码去掉了 fall 吸引子"？
"""
import json
import numpy as np
import torch

from omni_csi.data import load_corpus
from omni_csi.evaluate import predict_segments
from omni_csi.ontology import CLASSES
from omni_csi.run_eval import load_model


def eval_set(model, c, segs, allowed, name):
    res = predict_segments(model, {"p03": c}, "p03", segs, allowed=allowed, device="cuda")
    L = res["logits"].copy()
    mask = np.full(L.shape[1], -1e9)
    mask[allowed] = 0
    L = L + mask[None, :]
    pred = L.argmax(1)
    y = np.asarray(res["y"])
    acc = float((pred == y).mean())
    per = {}
    for i in allowed:
        m = y == i
        per[CLASSES[i]] = round(float((pred[m] == i).mean()), 3) if m.sum() else None
    # 预测分布
    dist = {CLASSES[i]: int((pred == i).sum()) for i in allowed}
    print(f"{name:28s} acc={acc:.4f} per={per} pred_dist={dist}")
    return {"name": name, "allowed": [CLASSES[i] for i in allowed],
            "acc": acc, "per_class_recall": per, "pred_dist": dist}


def main():
    model, ckpt = load_model("results/sw_p03/ckpt.pt", "cuda")
    c = load_corpus("p03")
    segs = ckpt["splits"]["p03"][2]
    out = []
    out.append(eval_set(model, c, segs, [0, 1, 2, 8], "P03 active (empty/walk/run/sit)"))
    out.append(eval_set(model, c, segs, [0, 1, 2], "3-class (drop sit)"))
    out.append(eval_set(model, c, segs, [0, 1], "2-class (empty/walk)"))
    out.append(eval_set(model, c, segs, list(range(10)), "all 10 ontology classes"))
    out.append(eval_set(model, c, segs, [0, 1, 2, 7, 8], "P03 + fall (fall attractor)"))
    with open("results/p03_output_space_ablation.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
