# -*- coding: utf-8 -*-
"""统一模型训练入口。

示例：
  python -m omni_csi.train --mode indomain --epochs 40 --seed 0 --out results/indomain_s0
  python -m omni_csi.train --mode lodo --target sw --epochs 40 --seed 0 --out results/lodo_sw_s0
  python -m omni_csi.train --mode espfi_env --env 4 --epochs 40 --seed 0
  python -m omni_csi.train --mode espfi_loso --subject 1 --epochs 40 --seed 0
  python -m omni_csi.train --mode 3do_day --day 2 --epochs 40 --seed 0
  python -m omni_csi.train --mode p03 --epochs 40 --seed 0
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from omni_csi.data import (BalancedBatchSampler, Corpus, load_corpora, make_input,
                           split_3do_day, split_espfi_env, split_espfi_subject,
                           split_indomain, split_lodo)
from omni_csi.evaluate import evaluate_corpora
from omni_csi.losses import domain_ce, masked_ce, supcon
from omni_csi.model import OmniCSI
from omni_csi.ontology import CLASSES, COMMON4_IDX, DATASETS, N_CLASS
from omni_csi.tta import frechet_score


def build_splits(mode, corpora, args):
    if mode == "indomain":
        return split_indomain(corpora, seed=args.seed)
    if mode == "lodo":
        return split_lodo(corpora, args.target, seed=args.seed)
    if mode == "espfi_env":
        return split_espfi_env(corpora, args.env, seed=args.seed)
    if mode == "espfi_loso":
        return split_espfi_subject(corpora, args.subject, seed=args.seed)
    if mode == "3do_day":
        return split_3do_day(corpora, args.day, seed=args.seed)
    if mode == "p03":
        # SW 全部训练，P03 全部测试；SW 内再切 85/15 做 val
        tr, va, _ = split_lodo({"sw": corpora["sw"]}, "none", seed=args.seed)["sw"]
        return {"sw": (tr, va, []), "p03": ([], [], list(range(corpora["p03"].n_seg)))}
    raise ValueError(mode)


def merge_arrays(corpora: dict[str, Corpus]):
    offset = {}
    Xs, ys, ds_idx, ds_id, kreal, segs = [], [], [], [], [], []
    n = 0
    for i, (name, c) in enumerate(corpora.items()):
        offset[name] = n
        Xs.append(c.X)
        ys.append(c.y)
        ds_idx.append(np.full(len(c.y), i, np.int64))
        ds_id.append(np.full(len(c.y), DATASETS[name]["id"], np.int64))
        kreal.append(np.full(len(c.y), c.k_real, np.int64))
        n += len(c.y)
    return {
        "X": np.concatenate(Xs),
        "y": np.concatenate(ys),
        "ds_idx": np.concatenate(ds_idx),
        "ds_id": np.concatenate(ds_id),
        "kreal": np.concatenate(kreal),
        "offset": offset,
        "n": n,
    }


@torch.no_grad()
def compute_reference(model, corpora, train, val, merged, names, device):
    """源域特征均值/方差、类原型、漂移门阈值。"""
    model.eval()
    Zraw, Zemb, Y = [], [], []
    for name in names:
        c = corpora[name]
        seg2idx = c.seg_to_idx()
        idx = []
        for s in train[name]:
            ids = seg2idx[s]
            if len(ids) > 8:
                sel = np.linspace(0, len(ids) - 1, 8).astype(int)
                ids = [ids[i] for i in sel]
            idx.extend(ids)
        if not idx:
            continue
        for j in range(0, len(idx), 512):
            ii = np.asarray(idx[j:j + 512])
            x = make_input(c.X[ii], c.k_real, train=False,
                           channels=getattr(model, "in_ch", 4)).to(device)
            out = model(x)
            Zraw.append(out["z"].cpu())
            Zemb.append(out["embed"].cpu())
            Y.append(torch.as_tensor(c.y[ii]))
    Zraw = torch.cat(Zraw) if Zraw else torch.zeros(0, model.emb_dim)
    Zemb = torch.cat(Zemb) if Zemb else torch.zeros(0, model.emb_dim)
    Y = torch.cat(Y) if Y else torch.zeros(0, dtype=torch.long)
    mu = Zraw.mean(0)
    sd = Zraw.std(0, unbiased=False) + 1e-6
    P = torch.zeros(N_CLASS, Zemb.shape[1])
    present = torch.zeros(N_CLASS, dtype=torch.bool)
    counts = torch.zeros(N_CLASS)
    for cidx in range(N_CLASS):
        m = Y == cidx
        counts[cidx] = float(m.sum())
        if m.sum() >= 2:
            P[cidx] = F.normalize(Zemb[m].mean(0), dim=0)
            present[cidx] = True
    priors = counts / counts.sum().clamp(min=1)
    # 源域留出段的漂移分（校准门限）：优先用 val，没 val 才用 train 子集
    scores = []
    for name in names:
        c = corpora[name]
        seg2idx = c.seg_to_idx()
        hold = val.get(name) or train[name][:200]
        idx = []
        for s in hold:
            idx.extend(seg2idx[s][:4])
        if not idx:
            continue
        for j in range(0, len(idx), 256):
            ii = np.asarray(idx[j:j + 256])
            x = make_input(c.X[ii], c.k_real, train=False,
                           channels=getattr(model, "in_ch", 4)).to(device)
            z = model(x)["z"].cpu()
            scores.append(float(frechet_score(z, mu, sd)))
    scores = np.asarray(scores, float)
    thr = float(np.quantile(scores, 0.95)) if len(scores) else 1.0
    return {
        "source_mu": mu.numpy(),
        "source_sd": sd.numpy(),
        "prototypes": P.numpy(),
        "prototypes_present": present.numpy(),
        "source_priors": priors.numpy(),
        "drift_scores_source": scores.tolist(),
        "drift_thr": max(thr, 0.5),
        "drift_thr_q99": float(np.quantile(scores, 0.99)) if len(scores) else 1.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True,
                    choices=["indomain", "lodo", "espfi_env", "espfi_loso", "3do_day", "p03"])
    ap.add_argument("--target", default="sw")
    ap.add_argument("--env", type=int, default=4)
    ap.add_argument("--subject", type=int, default=1)
    ap.add_argument("--day", type=int, default=2)
    ap.add_argument("--datasets", default="sw,espfi,losnlos,3do")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--per-ds", type=int, default=16)
    ap.add_argument("--width", type=int, default=24)
    ap.add_argument("--channels", type=int, default=4, choices=[1, 2, 3, 4])
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--w-sup", type=float, default=0.2)
    ap.add_argument("--w-dann", type=float, default=0.1)
    ap.add_argument("--dann", type=int, default=1)
    ap.add_argument("--val-every", type=int, default=5)
    ap.add_argument("--common4", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)

    if args.mode == "p03":
        all_names = ["sw", "p03"]
        train_names = ["sw"]
        corpora_all = load_corpora(all_names)
        splits = build_splits(args.mode, corpora_all, args)
    elif args.mode == "lodo":
        all_names = args.datasets.split(",")
        train_names = [n for n in all_names if n != args.target]
        corpora_all = load_corpora(all_names)
        splits = build_splits(args.mode, corpora_all, args)
    elif args.mode in ("espfi_env", "espfi_loso"):
        all_names = ["espfi"]
        train_names = all_names
        corpora_all = load_corpora(all_names)
        splits = build_splits(args.mode, corpora_all, args)
    elif args.mode == "3do_day":
        all_names = ["3do"]
        train_names = all_names
        corpora_all = load_corpora(all_names)
        splits = build_splits(args.mode, corpora_all, args)
    else:
        all_names = args.datasets.split(",")
        train_names = all_names
        corpora_all = load_corpora(all_names)
        splits = build_splits(args.mode, corpora_all, args)

    corpora = {n: corpora_all[n] for n in train_names}
    merged = merge_arrays(corpora)
    if args.common4:
        for n in list(splits.keys()):
            lab = corpora_all[n].seg_label()
            splits[n] = tuple([s for s in part if lab[s] in COMMON4_IDX]
                              for part in splits[n])
    train = {n: splits[n][0] for n in train_names if n in splits}
    print("train datasets:", train_names)
    print("train segs:", {n: len(v) for n, v in train.items()})
    print("val segs:", {n: len(splits[n][1]) for n in train_names if n in splits})
    print("test segs:", {n: len(splits[n][2]) for n in all_names if n in splits})

    model = OmniCSI(width=args.width, n_domains=len(train_names) if args.dann else 0,
                    in_ch=args.channels).to(device)
    print("params:", model.n_params())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    warm = max(1, int(0.05 * args.epochs * args.steps))

    def lr_lambda(step):
        if step < warm:
            return step / warm
        p = (step - warm) / max(1, args.epochs * args.steps - warm)
        return 0.5 * (1 + np.cos(np.pi * p))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    active_masks = torch.zeros(len(train_names), N_CLASS, dtype=torch.bool)
    for i, n in enumerate(train_names):
        if args.common4:
            active_masks[i, COMMON4_IDX] = True
        else:
            active_masks[i, [CLASSES.index(x) for x in DATASETS[n]["classes"]]] = True
    active_masks = active_masks.to(device)

    best = -1.0
    best_state = None
    hist = []
    global_step = 0
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        sampler = BalancedBatchSampler(
            corpora, train, per_ds=args.per_ds, steps=args.steps,
            seed=args.seed * 1000 + ep, offset=merged["offset"])
        run_loss, run_ce, run_sup, run_dom, nb = 0.0, 0.0, 0.0, 0.0, 0
        for batch in sampler:
            idx = np.asarray(batch, np.int64)
            x = make_input(merged["X"][idx], merged["kreal"][idx], train=True,
                           channels=args.channels).to(device)
            y = torch.as_tensor(merged["y"][idx], dtype=torch.long, device=device)
            ds = torch.as_tensor(merged["ds_idx"][idx], dtype=torch.long, device=device)
            active = active_masks[ds]
            out = model(x)
            loss_ce = masked_ce(out["logits"], y, active)
            loss_sup = supcon(out["embed"], y) if args.w_sup > 0 else out["logits"].new_zeros(())
            if args.dann and args.w_dann > 0 and "domain" in out:
                alpha = 2.0 / (1.0 + np.exp(-10.0 * global_step / max(1, args.epochs * args.steps))) - 1.0
                # 重算 domain 头（用当前 alpha）
                from omni_csi.model import grl
                dlog = model.domain_head(grl(out["z"], alpha))
                loss_dom = domain_ce(dlog, ds)
            else:
                loss_dom = out["logits"].new_zeros(())
            loss = loss_ce + args.w_sup * loss_sup + args.w_dann * loss_dom
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            global_step += 1
            nb += 1
            run_loss += float(loss.detach())
            run_ce += float(loss_ce.detach())
            run_sup += float(loss_sup.detach())
            run_dom += float(loss_dom.detach())
        print(f"ep {ep+1:02d}/{args.epochs} loss {run_loss/nb:.3f} ce {run_ce/nb:.3f} "
              f"sup {run_sup/nb:.3f} dom {run_dom/nb:.3f} lr {sched.get_last_lr()[0]:.2e} "
              f"({time.time()-t0:.0f}s)")

        if (ep + 1) % args.val_every == 0 or ep == args.epochs - 1:
            model.eval()
            vm = evaluate_corpora(model, corpora_all, splits, which=1,
                                  allowed=COMMON4_IDX if args.common4 else None,
                                  device=device)
            accs = [v["acc"] for v in vm.values() if v["n_seg"] > 0]
            mean_acc = float(np.mean(accs)) if accs else 0.0
            hist.append({"epoch": ep + 1, "val": vm, "mean_acc": mean_acc})
            print("  val:", {k: round(v["acc"], 4) for k, v in vm.items()}, "mean", round(mean_acc, 4))
            if mean_acc > best:
                best = mean_acc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            model.train()

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    ref = compute_reference(model, corpora, train,
                            {n: splits[n][1] for n in train_names if n in splits},
                            merged, train_names, device)
    ckpt = {
        "state_dict": model.state_dict(),
        "args": vars(args),
        "names": {"train": train_names, "all": all_names},
        "splits": {n: [list(map(int, s)) for s in splits[n]] for n in splits},
        **ref,
    }
    torch.save(ckpt, os.path.join(args.out, "ckpt.pt"))
    with open(os.path.join(args.out, "history.json"), "w", encoding="utf-8") as f:
        json.dump(hist, f, ensure_ascii=False, indent=2)

    # 最终测试
    tm = evaluate_corpora(model, corpora_all, splits, which=2,
                          allowed=COMMON4_IDX if args.common4 else None,
                          device=device)
    print("test:", {k: round(v["acc"], 4) for k, v in tm.items()})

    def _jsonable(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        return str(o)

    with open(os.path.join(args.out, "test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"test": tm,
                   "ref": {k: v for k, v in ref.items()
                           if k not in ("source_mu", "source_sd", "prototypes")}},
                  f, ensure_ascii=False, indent=2, default=_jsonable)
    print("saved", args.out)


if __name__ == "__main__":
    main()
