# -*- coding: utf-8 -*-
"""漂移强度扫描：合成 gain/noise/roll/timewarp × level 0-5，比较 none/proto/bounded。"""
import argparse
import dataclasses
import json
import os

import numpy as np
import torch

from omni_csi.data import load_corpus
from omni_csi.evaluate import predict_segments, segment_metrics
from omni_csi.ontology import CLASSES, COMMON4_IDX, DATASETS
from omni_csi.run_eval import corrupt, load_model, make_tta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--common4", action="store_true")
    ap.add_argument("--kinds", default="gain,noise,roll,timewarp")
    ap.add_argument("--levels", default="0,1,2,3,4,5")
    ap.add_argument("--ttas", default="none,proto,bounded")
    ap.add_argument("--out", default="results/drift_sweep.json")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ckpt = load_model(args.ckpt, device)
    c = load_corpus(args.dataset)
    allowed = COMMON4_IDX if args.common4 else [CLASSES.index(x) for x in DATASETS[args.dataset]["classes"]]
    segs = ckpt["splits"][args.dataset][2]
    lab = c.seg_label()
    segs = [s for s in segs if lab[s] in allowed]

    out = []
    for kind in args.kinds.split(","):
        for level in [int(x) for x in args.levels.split(",")]:
            X2 = corrupt(c.X, kind, level)
            c2 = dataclasses.replace(c, X=X2)
            for tta_name in args.ttas.split(","):
                tta = make_tta(tta_name, ckpt, device)
                res = predict_segments(model, {args.dataset: c2}, args.dataset,
                                       segs, tta=tta, allowed=allowed, device=device)
                m = segment_metrics(res, allowed)
                out.append({
                    "kind": kind, "level": level, "tta": tta_name,
                    "acc": m["acc"], "macro_f1": m["macro_f1"], "fall_f1": m["fall_f1"],
                    "drift": float(np.mean(tta.drift)) if tta is not None and tta.drift else None,
                    "gated": float(np.mean(tta.gated)) if tta is not None and tta.gated else None,
                })
                print(f"{kind:8s} L{level} {tta_name:8s} acc={m['acc']:.4f} "
                      f"f1={m['macro_f1']:.4f} drift={out[-1]['drift']} gate={out[-1]['gated']}")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("saved", args.out)


if __name__ == "__main__":
    main()
