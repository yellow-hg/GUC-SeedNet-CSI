# -*- coding: utf-8 -*-
"""段级 bootstrap 95% CI：对已有 checkpoint 重新推理，避免依赖未保存的逐段预测。"""
import argparse
import json
import os

import numpy as np
import torch

from omni_csi.data import load_corpus
from omni_csi.evaluate import predict_segments
from omni_csi.ontology import CLASSES, COMMON4_IDX, DATASETS
from omni_csi.run_eval import load_model


def metrics_from_pred(y, pred, allowed):
    acc = float((y == pred).mean())
    f1s = []
    for c in allowed:
        tp = ((pred == c) & (y == c)).sum()
        fp = ((pred == c) & (y != c)).sum()
        fn = ((pred != c) & (y == c)).sum()
        f1s.append(2 * tp / max(2 * tp + fp + fn, 1))
    return acc, float(np.mean(f1s))


def boot(y, pred, allowed, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    accs, f1s = [], []
    N = len(y)
    for _ in range(n):
        ii = rng.integers(0, N, N)
        a, f = metrics_from_pred(y[ii], pred[ii], allowed)
        accs.append(a); f1s.append(f)
    return (float(np.mean(accs)), float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5)),
            float(np.mean(f1s)), float(np.percentile(f1s, 2.5)), float(np.percentile(f1s, 97.5)))


def run(ckpt_path, dataset, common4, out):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ckpt = load_model(ckpt_path, device)
    c = load_corpus(dataset)
    allowed = COMMON4_IDX if common4 else [CLASSES.index(x) for x in DATASETS[dataset]["classes"]]
    segs = [s for s in ckpt["splits"][dataset][2] if c.seg_label()[s] in allowed]
    res = predict_segments(model, {dataset: c}, dataset, segs, allowed=allowed, device=device)
    L = res["logits"].copy()
    L[:, [i for i in range(L.shape[1]) if i not in allowed]] = -1e9
    pred = L.argmax(1)
    y = np.asarray(res["y"])
    a, f = metrics_from_pred(y, pred, allowed)
    b = boot(y, pred, allowed)
    out[os.path.basename(os.path.dirname(ckpt_path)) + f"_{dataset}" + ("_common4" if common4 else "")] = {
        "n_seg": int(len(y)), "acc": a, "macro_f1": f,
        "acc_boot_mean": b[0], "acc_ci95": [b[1], b[2]],
        "f1_boot_mean": b[3], "f1_ci95": [b[4], b[5]],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/bootstrap_ci.json")
    args = ap.parse_args()
    out = {}
    # joint common4
    for ds in ["sw", "espfi", "losnlos"]:
        run("results/indomain_common4/ckpt.pt", ds, True, out)
    # LODO common4
    for t in ["sw", "espfi", "losnlos"]:
        run(f"results/lodo_common4_{t}/ckpt.pt", t, True, out)
    # in-domain full
    for ds in ["sw", "espfi", "losnlos", "3do"]:
        run("results/indomain_erm/ckpt.pt", ds, False, out)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
