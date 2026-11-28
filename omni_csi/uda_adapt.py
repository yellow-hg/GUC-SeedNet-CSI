# -*- coding: utf-8 -*-
"""无标签目标适应基线：Tent（只更新 GroupNorm affine）/ SHOT（更新编码器 + 伪标签）。

公平性：默认 inductive —— 目标段随机对半，adapt 半区只用无标签窗口，eval 半区完全不参与适应。
支持 --transductive 用全部目标窗适应、全量评估（需在论文中明确标注）。
"""
import argparse
import copy
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from omni_csi.data import load_corpus, make_input
from omni_csi.evaluate import predict_segments, segment_metrics
from omni_csi.ontology import CLASSES, COMMON4_IDX, DATASETS
from omni_csi.run_eval import load_model


def allowed_idx(dataset, common4):
    return COMMON4_IDX if common4 else [CLASSES.index(x) for x in DATASETS[dataset]["classes"]]


def get_params(model, method):
    if method == "tent":
        params = []
        for m in model.modules():
            if isinstance(m, nn.GroupNorm):
                params += [m.weight, m.bias]
        return params
    if method == "shot":
        return [p for n, p in model.named_parameters() if not n.startswith("head.")]
    if method == "full":
        return [p for p in model.parameters()]
    raise ValueError(method)


def adapt(model, X, kreal, active, method, epochs, lr, batch, device, seed=0):
    rng = np.random.default_rng(seed)
    params = get_params(model, method)
    opt = torch.optim.Adam(params, lr=lr)
    model.train()
    n = len(X)
    for ep in range(epochs):
        perm = rng.permutation(n)
        tot = 0.0
        nb = 0
        for st in range(0, n, batch):
            ii = perm[st:st + batch]
            x = make_input(X[ii], kreal[ii], train=False,
                           channels=getattr(model, "in_ch", 4)).to(device)
            out = model(x)
            logits = out["logits"]
            active_b = active[None, :].expand(len(ii), -1)
            p = F.softmax(logits.masked_fill(~active_b, -1e4), dim=1)
            ent = -(p * torch.log(p + 1e-8)).sum(1)
            conf = p.max(1).values
            mask = (conf > 0.5).float()
            loss_ent = (ent * mask).sum() / mask.sum().clamp(min=1)
            marg = p.mean(0)
            loss_div = -(marg * torch.log(marg + 1e-8)).sum()
            loss = loss_ent - 0.1 * loss_div
            if method in ("shot", "full"):
                pred = p.argmax(1)
                loss_ce = (F.cross_entropy(logits.masked_fill(~active_b, -1e4), pred,
                                           reduction="none") * mask).sum() / mask.sum().clamp(min=1)
                loss = loss + 1.0 * loss_ce
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            tot += float(loss.detach())
            nb += 1
        print(f"  adapt ep {ep+1}/{epochs} loss {tot/max(nb,1):.3f}")
    model.eval()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--common4", action="store_true")
    ap.add_argument("--method", default="tent", choices=["tent", "shot", "full"])
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--transductive", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ckpt = load_model(args.ckpt, device)
    c = load_corpus(args.dataset)
    allowed = allowed_idx(args.dataset, args.common4)
    lab = c.seg_label()
    segs = [s for s in ckpt["splits"][args.dataset][2] if lab[s] in allowed]
    if len(segs) < 4:
        print("too few segments", len(segs))
        return
    rng = np.random.default_rng(0)
    rng.shuffle(segs)
    if args.transductive:
        adapt_segs, eval_segs = segs, segs
    else:
        half = len(segs) // 2
        adapt_segs, eval_segs = segs[:half], segs[half:]
    seg2 = c.seg_to_idx()
    idx = np.concatenate([np.asarray(seg2[s]) for s in adapt_segs])
    X = c.X[idx]
    kreal = np.full(len(idx), c.k_real, np.int64)
    active = torch.zeros(len(CLASSES), dtype=torch.bool, device=device)
    active[allowed] = True

    # baseline on eval half
    base_res = predict_segments(model, {args.dataset: c}, args.dataset, eval_segs,
                                allowed=allowed, device=device)
    base = segment_metrics(base_res, allowed)
    print("baseline", base["acc"], base["macro_f1"])

    adapted = copy.deepcopy(model)
    adapt(adapted, X, kreal, active, args.method, args.epochs, args.lr, args.batch, device)
    res = predict_segments(adapted, {args.dataset: c}, args.dataset, eval_segs,
                           allowed=allowed, device=device)
    m = segment_metrics(res, allowed)
    print("adapted ", m["acc"], m["macro_f1"])
    out = {"dataset": args.dataset, "common4": args.common4, "method": args.method,
           "transductive": args.transductive, "n_adapt_seg": len(adapt_segs),
           "n_eval_seg": len(eval_segs), "baseline": base, "adapted": m}
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print("saved", args.out)


if __name__ == "__main__":
    main()
