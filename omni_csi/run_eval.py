# -*- coding: utf-8 -*-
"""加载检查点，做 TTA / 阈值 / 共性 4 类 / 漂移扫描评测。

示例：
  python -m omni_csi.run_eval --ckpt results/indomain_v2/ckpt.pt --dataset sw --tta bounded
  python -m omni_csi.run_eval --ckpt results/lodo_sw_s0/ckpt.pt --dataset sw --common4 --tta bounded
  python -m omni_csi.run_eval --ckpt ... --dataset espfi --corrupt gain --level 3
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os

import numpy as np
import torch

from omni_csi.data import Corpus, load_corpus, make_input
from omni_csi.evaluate import predict_segments, segment_metrics, selective_metrics
from omni_csi.model import OmniCSI
from omni_csi.ontology import CLASSES, COMMON4, DATASETS
from omni_csi.tta import (BoundedTTA, SourceReference, conformal_tau,
                          score_from_logits, unsupervised_tau)


def load_model(ckpt_path: str, device="cuda"):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    args = ckpt["args"]
    n_dom = len(ckpt["names"]["train"]) if args.get("dann", 1) else 0
    model = OmniCSI(width=args.get("width", 24), n_domains=n_dom,
                    in_ch=args.get("channels", 4)).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def make_tta(kind: str, ckpt: dict, device="cuda"):
    if kind == "none":
        return None
    ref = SourceReference.from_checkpoint(ckpt).to(device)
    kw = dict(recenter=True, proto=True, gate=False)
    if kind == "recenter":
        kw.update(proto=False)
    elif kind == "proto":
        kw.update(recenter=False)
    elif kind == "bounded":
        # 默认“有界”= 只更新原型 + 漂移门；recenter 在实验中被证明更易负迁移
        kw.update(recenter=False, proto=True, gate=True)
    elif kind == "bounded_recenter":
        kw.update(proto=False, gate=True)
    elif kind == "bounded_proto":
        kw.update(recenter=False, gate=True)
    elif kind != "full":
        raise ValueError(kind)
    return BoundedTTA(ref, device=device, **kw)


def corrupt(X: np.ndarray, kind: str, level: int, seed=0) -> np.ndarray:
    """对 [N,200,64] 幅度做可复现的漂移注入。level 0-5。"""
    if level <= 0 or kind == "none":
        return X
    rng = np.random.default_rng(seed)
    s = level / 5.0
    Y = X.astype(np.float32)
    if kind == "gain":
        # 频率选择性增益：平滑随机曲线，强度随 level 增大
        k = np.linspace(-1, 1, Y.shape[-1])
        curve = 1.0 + s * (0.35 * np.sin(3 * np.pi * k + rng.uniform(0, 6.28))
                           + 0.15 * np.cos(7 * np.pi * k + rng.uniform(0, 6.28)))
        Y = Y * curve[None, None, :]
    elif kind == "noise":
        sigma = 0.05 + 0.35 * s
        Y = Y + rng.normal(0, sigma * Y.mean(axis=(1, 2), keepdims=True), size=Y.shape)
    elif kind == "roll":
        # 子载波循环平移 + 轻微置换，模拟天线/几何变化
        shift = int(round(s * 12))
        Y = np.roll(Y, shift, axis=2)
    elif kind == "timewarp":
        # 时间轴线性拉伸/压缩（torch 插值，避免逐子载波循环）
        import torch.nn.functional as F
        factor = 1.0 + 0.25 * s
        t = torch.as_tensor(Y).permute(0, 2, 1)          # [N,64,200]
        new_t = max(50, int(round(200 * factor)))
        out = F.interpolate(t, size=new_t, mode="linear", align_corners=False)
        if new_t >= 200:
            out = out[:, :, :200]
        else:
            out = torch.cat([out, out[:, :, -1:].repeat(1, 1, 200 - new_t)], dim=2)
        Y = out.permute(0, 2, 1).numpy()
    return Y.astype(np.float16)


def threshold_report(res: dict, allowed: list[int], seed=0, reps=20) -> dict:
    scores, probs = score_from_logits(res["logits"], allowed)
    y = np.asarray(res["y"])
    pred = probs.argmax(1)
    out = {"fixed": {}, "conformal_sup": None, "conformal_unsup": None}
    for tau in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        m = selective_metrics(res, allowed, tau)
        out["fixed"][str(tau)] = m

    # 监督保形：每类 K 个标注段校准 tau，剩余测试（重复随机划分）
    rng = np.random.default_rng(seed)
    accs, covs = [], []
    by_class = {c: np.where(y == c)[0].tolist() for c in allowed}
    for _ in range(reps):
        calib, test = [], []
        for c, ids in by_class.items():
            ids = list(ids)
            rng.shuffle(ids)
            k = max(1, min(2, len(ids) // 3))
            calib.extend(ids[:k])
            test.extend(ids[k:])
        if not calib or not test:
            continue
        tau = conformal_tau(scores[calib], alpha=0.10)
        m = selective_metrics(res, allowed, tau)
        # selective_metrics 用全部段；这里在测试段上重算
        pr = pred[test]
        conf = 1 - scores[test]
        accept = (1 - conf) <= tau
        if accept.sum():
            accs.append(float((pr[accept] == y[test][accept]).mean()))
            covs.append(float(accept.mean()))
    out["conformal_sup"] = {"coverage": float(np.mean(covs)) if covs else None,
                            "selective_acc": float(np.mean(accs)) if accs else None,
                            "reps": len(accs)}

    # 无监督：前半流定阈值，后半流测试
    accs, covs = [], []
    n = len(scores)
    for _ in range(reps):
        idx = rng.permutation(n)
        half = n // 2
        tau = unsupervised_tau(scores[idx[:half]], coverage=0.80)
        test = idx[half:]
        accept = scores[test] <= tau
        if accept.sum():
            accs.append(float((pred[test][accept] == y[test][accept]).mean()))
            covs.append(float(accept.mean()))
    out["conformal_unsup"] = {"coverage": float(np.mean(covs)) if covs else None,
                              "selective_acc": float(np.mean(accs)) if accs else None,
                              "reps": len(accs)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--tta", default="none",
                    choices=["none", "recenter", "proto", "full", "bounded",
                             "bounded_recenter", "bounded_proto"])
    ap.add_argument("--common4", action="store_true")
    ap.add_argument("--corrupt", default="none",
                    choices=["none", "gain", "noise", "roll", "timewarp"])
    ap.add_argument("--level", type=int, default=0)
    ap.add_argument("--threshold", action="store_true")
    ap.add_argument("--pool", default="mean", choices=["mean", "max", "median", "center", "maxprob"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ckpt = load_model(args.ckpt, device)
    c = load_corpus(args.dataset)
    segs_all = ckpt["splits"][args.dataset][1 if args.split == "val" else 2]
    allowed = [CLASSES.index(x) for x in (COMMON4 if args.common4 else DATASETS[args.dataset]["classes"])]
    labels = c.seg_label()
    segs = [s for s in segs_all if labels[s] in allowed]
    X2 = corrupt(c.X, args.corrupt, args.level)
    c2 = dataclasses.replace(c, X=X2)

    tta = make_tta(args.tta, ckpt, device)
    res = predict_segments(model, {args.dataset: c2}, args.dataset, segs,
                           tta=tta, allowed=allowed, pool=args.pool, device=device)
    m = segment_metrics(res, allowed)
    out = {"dataset": args.dataset, "split": args.split, "tta": args.tta,
           "common4": args.common4, "corrupt": args.corrupt, "level": args.level,
           "metrics": m}
    if tta is not None:
        out["tta_drift_mean"] = float(np.mean(tta.drift)) if tta.drift else None
        out["tta_gated_frac"] = float(np.mean(tta.gated)) if tta.gated else None
    if args.threshold:
        out["threshold"] = threshold_report(res, allowed)
    print(json.dumps({k: v for k, v in out.items() if k != "metrics"}, ensure_ascii=False))
    print("metrics acc=%.4f macroF1=%.4f fallF1=%s" % (m["acc"], m["macro_f1"], m["fall_f1"]))
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
