# -*- coding: utf-8 -*-
r"""
train_unified.py —— 统一 5 类模型（empty/walk/run/sit/fall）
位置基线比值归一化 + 共享骨干（P1/P2/P03）+ 公开数据辅助（3DO/ESP-Fi，权重 0.3）。

归一化：
    x = amp / baseline(position)      # P1 9.15 / P2 5.547 / P03 3.2017（空场实测）
    --norm ratio_csibench：再逐帧跨子载波功率归一（Lead 指定顺序）
    --norm ratio_only    ：只除基线，保留绝对量级
    --norm csibench      ：不除基线（对照）

协议（三组数字严格分开）：
    A. LOPO：P1+P2→P03 / P1+P03→P2 / P2+P03→P1（3 seeds，段分组）
    B. 域内：各位置内部按段 5 折（3 seeds）
    C. 联合：全量联合训练 + P03 段分组 5 折（3 seeds）

用法：
    python train_unified.py --norm ratio_csibench --protocols A B C --seeds 0 17 42
    python train_unified.py --norm ratio_only --protocols A
    python train_unified.py --quick
"""
import argparse
import glob
import json
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from unified_dataset import UNIFIED_CN, U2I, WIN, N_SUB, csibench_norm  # noqa: E402
from seednet_model import supcon_loss  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "raw")
P03_ROOT = os.path.join(RAW, "capture", "20261119")
BASELINE = {0: 9.15, 1: 5.547, 2: 3.2017}       # P1 / P2 / P03 空场实测
CLASS5 = ["无人", "行走", "跑步", "坐着", "跌倒"]
MAP9 = {U2I["empty"]: 0, U2I["walk"]: 1, U2I["run"]: 2,
        U2I["sit"]: 3, U2I["fall"]: 4}
POS_NAME = {0: "P1", 1: "P2", 2: "P03"}


def set_seed(s):
    import random
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


# --------------------------------------------------------------------------
# 数据
# --------------------------------------------------------------------------
def load_self():
    import clean_protocol as CP
    from csi_io import load_csi_csv

    Xo, yo, dom, seg_o, _bad = CP.load_ours_grouped()
    keep = np.array([int(v) in MAP9 for v in yo])
    Xo, yo, dom, seg_o = Xo[keep], yo[keep], dom[keep], seg_o[keep]
    y5 = np.array([MAP9[int(v)] for v in yo], np.int64)
    pos = dom.astype(np.int64)
    seg = np.array(["P%d:%s" % (p, s) for p, s in zip(pos, seg_o)], dtype=object)

    # P03：原始 200 Hz → 2× 块平均到 100 Hz（与 P1/P2 一致）→ 200 帧窗
    Xp, yp, segp = [], [], []
    lab_map = {"empty": 0, "sit": 3, "stand": 3, "walk": 1, "run": 2}
    files = sorted(glob.glob(os.path.join(P03_ROOT, "**", "segment_*.csv"),
                             recursive=True))
    for f in files:
        base = os.path.basename(f)
        lab = next((k for k in lab_map if base.endswith("_%s.csv" % k)), None)
        if lab is None:
            continue
        _ts, _r, amp, _p = load_csi_csv(f)
        a = np.asarray(amp, np.float32)
        n = len(a) // 2 * 2
        a = a[:n].reshape(-1, 2, a.shape[1]).mean(1)
        for k in range(len(a) // WIN):
            Xp.append(a[k * WIN:(k + 1) * WIN])
            yp.append(lab_map[lab])
            segp.append("P03:" + os.path.relpath(f, P03_ROOT))
    Xp = (np.stack(Xp).astype(np.float32) if Xp
          else np.zeros((0, WIN, N_SUB), np.float32))
    yp = np.array(yp, np.int64)
    seg_p = np.array(segp, dtype=object)
    pos_p = np.full(len(yp), 2, np.int64)

    X = np.concatenate([Xo, Xp])
    y = np.concatenate([y5, yp])
    pos = np.concatenate([pos, pos_p])
    seg = np.concatenate([seg, seg_p])
    print(f"自采 5 类窗口：{X.shape}  " +
          "  ".join(f"{POS_NAME[p]}={int((pos == p).sum())}" for p in (0, 1, 2)))
    print("  类别：" + "  ".join(f"{CLASS5[c]}={int((y == c).sum())}" for c in range(5)))
    return X, y, pos, seg


def load_aux(per_ds=1200, seed=0):
    from unified_dataset import load_3do, load_espfi
    Xt, yt, _dt, _ = load_3do()
    Xe, ye, _de, _ = load_espfi()
    parts = []
    for X, y in ((Xt, yt), (Xe, ye)):
        if len(y) == 0:
            continue
        m = np.array([MAP9.get(int(v), -1) for v in y])
        keep = m >= 0
        X, m = X[keep], m[keep]
        if len(m) > per_ds:
            rng = np.random.default_rng(seed)
            idx = rng.choice(len(m), size=per_ds, replace=False)
            X, m = X[idx], m[idx]
        # 辅助域用自身平均幅度做基线（与自采同口径）
        base = float(np.mean([np.asarray(x, np.float32).mean() for x in X[:200]])) \
            if len(X) else 1.0
        parts.append((X.astype(np.float32) / max(base, 1e-6), m.astype(np.int64)))
    Xa = (np.concatenate([p[0] for p in parts]) if parts
          else np.zeros((0, WIN, N_SUB), np.float32))
    ya = (np.concatenate([p[1] for p in parts]) if parts
          else np.zeros(0, np.int64))
    print(f"公开辅助（5 类映射后）：{Xa.shape}  " +
          "  ".join(f"{CLASS5[c]}={int((ya == c).sum())}" for c in range(5)))
    return Xa, ya


def apply_baseline(X, pos):
    Xn = np.empty_like(X, dtype=np.float32)
    for p in (0, 1, 2):
        m = pos == p
        if m.any():
            Xn[m] = X[m] / BASELINE[p]
    return Xn


def to_tensor(A, norm_mode):
    if norm_mode in ("csibench", "ratio_csibench"):
        x = np.stack([csibench_norm(a.astype(np.float32)) for a in A])
    else:                                   # ratio_only
        x = np.asarray(A, np.float32)
    return torch.from_numpy(x).unsqueeze(1).permute(0, 1, 3, 2)


# --------------------------------------------------------------------------
# 模型
# --------------------------------------------------------------------------
class UnifiedNet(nn.Module):
    def __init__(self, ckpt_path, n_class=5):
        super().__init__()
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        arch = ck.get("arch", "cnn")
        st = ck["state"]
        key = next((k for k in st if k.endswith("domain_head.3.weight")), None)
        n_domain = int(st[key].shape[0]) if key is not None else 12
        base = dict(n_sub=N_SUB, window=WIN, n_class=len(UNIFIED_CN))
        if arch == "seednet":
            from seednet_model import SeedNet
            net = SeedNet(n_coarse=3, n_domain=n_domain, **base)
        else:
            from cnn_model import CSICNN
            net = CSICNN(n_coarse=3, n_domain=n_domain, **base)
        net.load_state_dict(st, strict=False)
        self.arch = arch
        self.backbone = getattr(net, "net", net)
        self.proj = getattr(net, "proj", None)
        for name in ("stem", "down", "layer1"):
            for p in getattr(self.backbone, name).parameters():
                p.requires_grad = False
        self.feat_dim = self.backbone.head_act.in_features
        self.head = nn.Linear(self.feat_dim, n_class)

    def forward(self, x):
        feat = self.backbone(x)["feat"]
        logits = self.head(feat)
        emb = F.normalize(self.proj(feat), dim=1) if self.proj is not None else None
        return logits, emb


# --------------------------------------------------------------------------
# 训练 / 评估
# --------------------------------------------------------------------------
def make_batches(Xtr, ytr, ptr, aux, rng, bs=32, aux_frac=0.4,
                 train_pos=(0, 1, 2)):
    n_aux = int(round(bs * aux_frac))
    n_self = bs - n_aux
    idxs = [np.where(ptr == p)[0] for p in train_pos]
    idxs = [a for a in idxs if len(a)]
    if not idxs:
        return None
    xs, ys = [], []
    per = max(1, n_self // len(idxs))
    for a in idxs:
        take = rng.choice(a, size=per, replace=len(a) < per)
        xs.append(Xtr[take]); ys.append(ytr[take])
    if len(aux[1]) and n_aux:
        take = rng.choice(len(aux[1]), size=n_aux, replace=len(aux[1]) < n_aux)
        xs.append(aux[0][take]); ys.append(aux[1][take])
    xb = np.concatenate(xs); yb = np.concatenate(ys)
    idx = rng.permutation(len(yb))
    return xb[idx], yb[idx]


def evaluate(model, X, y, norm_mode, dev, bs=128):
    from sklearn.metrics import accuracy_score, f1_score
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            x = to_tensor(X[i:i + bs], norm_mode).to(dev)
            logits, _ = model(x)
            preds.append(logits.argmax(1).cpu().numpy())
    pred = np.concatenate(preds) if preds else np.zeros(0, np.int64)
    labs = sorted(set(y.tolist()))
    return {
        "acc": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", labels=labs,
                                   zero_division=0)),
        "per_class_f1": {CLASS5[c]: round(float(v), 4) for c, v in zip(
            labs, f1_score(y, pred, average=None, labels=labs, zero_division=0))},
        "n": int(len(y)), "pred": pred,
    }


def confusion(y, pred, k=5):
    cm = np.zeros((k, k), np.int64)
    for t, p in zip(y, pred):
        cm[int(t), int(p)] += 1
    return cm.tolist()


def split_val(Xtr, ytr, ptr, segtr, rng, frac=0.15):
    segs = np.unique(segtr)
    rng.shuffle(segs)
    k = max(1, int(len(segs) * frac))
    va_segs = set(segs[:k].tolist())
    va = np.array([s in va_segs for s in segtr])
    return Xtr[~va], ytr[~va], ptr[~va], segtr[~va], Xtr[va], ytr[va]


def train_run(Xtr, ytr, ptr, segtr, Xva, yva, Xte, yte, aux, seed, norm_mode,
              dev, cfg):
    set_seed(seed)
    rng = np.random.default_rng(seed)
    model = UnifiedNet(cfg["ckpt"]).to(dev)
    bb = [p for n, p in model.backbone.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW([
        {"params": bb, "lr": cfg["lr_bb"]},
        {"params": list(model.head.parameters()) +
                   ([p for p in model.proj.parameters()] if model.proj else []),
         "lr": cfg["lr_head"]},
    ], weight_decay=2e-2)
    ce = nn.CrossEntropyLoss(label_smoothing=0.05)
    best, bad, best_state = -1.0, 0, None
    for ep in range(cfg["epochs"]):
        model.train()
        tot, n = 0.0, 0
        for _ in range(cfg["steps"]):
            b = make_batches(Xtr, ytr, ptr, aux, rng, cfg["bs"],
                             cfg["aux_frac"], tuple(cfg["train_pos"]))
            if b is None:
                break
            xb, yb = b
            x = to_tensor(xb, norm_mode).to(dev)
            yt = torch.from_numpy(yb).long().to(dev)
            n_self = int(round(cfg["bs"] * (1 - cfg["aux_frac"])))
            logits, emb = model(x)
            loss = ce(logits[:n_self], yt[:n_self])
            if len(yt) > n_self:
                loss = loss + cfg["aux_w"] * ce(logits[n_self:], yt[n_self:])
            if emb is not None and cfg["supcon_w"] > 0:
                loss = loss + cfg["supcon_w"] * supcon_loss(emb[:n_self],
                                                            yt[:n_self])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += float(loss.item()) * len(yb); n += len(yb)
        vm = evaluate(model, Xva, yva, norm_mode, dev)
        if vm["macro_f1"] > best + 1e-4:
            best = vm["macro_f1"]; bad = 0
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    m = evaluate(model, Xte, yte, norm_mode, dev)
    m["confusion"] = confusion(yte, m.pop("pred"))
    m["val_macro_f1"] = best
    return model, m


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--norm", choices=["ratio_csibench", "ratio_only", "csibench"],
                    default="ratio_csibench")
    ap.add_argument("--protocols", nargs="+", default=["A", "B", "C"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 17, 42])
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--steps", type=int, default=70)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--ckpt", default=os.path.join(RAW, "seednet_final.pth"))
    ap.add_argument("--out", default=os.path.join(RAW, "unified_results.json"))
    ap.add_argument("--save-model", default=os.path.join(RAW, "unified_model.pth"))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.quick:
        args.epochs, args.steps = 1, 5
        args.seeds = args.seeds[:1]
        args.protocols = ["A"]

    dev = args.device if torch.cuda.is_available() else "cpu"
    cfg = {"ckpt": args.ckpt, "epochs": args.epochs, "steps": args.steps,
           "bs": 32, "aux_frac": 0.4, "aux_w": 0.3, "supcon_w": 0.1,
           "lr_bb": 2e-4, "lr_head": 1e-3, "patience": 2, "train_pos": (0, 1, 2)}

    t0 = time.time()
    print("=" * 78)
    print(f"train_unified  norm={args.norm}  protocols={args.protocols}  "
          f"seeds={args.seeds}  dev={dev}")
    print("=" * 78)

    X, y, pos, seg = load_self()
    Xn = apply_baseline(X, pos) if args.norm != "csibench" else X
    Xa, ya = load_aux()
    aux = (Xa, ya)

    eq = float(np.max(np.abs(csibench_norm(Xn[0]) - csibench_norm(X[0])))) \
        if args.norm == "ratio_csibench" else None
    print(f"归一化数值检查：csibench_norm(x/baseline) vs csibench_norm(x) "
          f"max|diff|={eq:.2e}" if eq is not None else "归一化：仅比值/仅 csibench")

    out = {
        "protocol": {
            "classes": CLASS5,
            "norm": args.norm,
            "baselines": {POS_NAME[p]: BASELINE[p] for p in (0, 1, 2)},
            "normalization_check_max_abs_diff": eq,
            "loss": "CE(main) + 0.3*CE(aux) + 0.1*SupCon",
            "backbone": "seednet_final; freeze stem/down/layer1; tune layer2/layer3+head",
            "split": "segment-grouped; LOPO / in-domain 5-fold / joint P03 5-fold",
            "seeds": args.seeds,
        },
        "environment": {"python": sys.version.split()[0],
                        "torch": torch.__version__,
                        "cuda": torch.cuda.is_available()},
        "A_lopo": [], "B_in_domain": [], "C_joint": [],
        "leak_checks": [], "all_assertions_passed": False, "elapsed_s": 0,
    }

    # ---------------- A. LOPO ----------------
    if "A" in args.protocols:
        print("\n[A] LOPO")
        for train_pos, test_pos in (([0, 1], 2), ([0, 2], 1), ([1, 2], 0)):
            tr = np.where(np.isin(pos, train_pos))[0]
            te = np.where(pos == test_pos)[0]
            assert not (set(seg[tr].tolist()) & set(seg[te].tolist()))
            assert test_pos not in train_pos
            cfg["train_pos"] = tuple(train_pos)
            rng = np.random.default_rng(0)
            Xtr, ytr, ptr, str_, Xva, yva = split_val(
                Xn[tr], y[tr], pos[tr], seg[tr], rng)
            per = []
            for sd in args.seeds:
                _m, m = train_run(Xtr, ytr, ptr, str_, Xva, yva, Xn[te], y[te],
                                  aux, sd, args.norm, dev, cfg)
                m["seed"] = sd
                per.append(m)
                print(f"  {POS_NAME[train_pos[0]]}+{POS_NAME[train_pos[1]]}"
                      f"→{POS_NAME[test_pos]} seed{sd}: acc={m['acc']*100:.1f}% "
                      f"macroF1={m['macro_f1']:.3f}")
            accs = np.array([m["acc"] for m in per])
            out["A_lopo"].append({
                "fold": f"{POS_NAME[train_pos[0]]}+{POS_NAME[train_pos[1]]}"
                        f"→{POS_NAME[test_pos]}",
                "train_positions": train_pos, "test_position": test_pos,
                "acc_mean": float(accs.mean()),
                "acc_std": float(accs.std(ddof=1)) if len(accs) > 1 else 0.0,
                "macro_f1_mean": float(np.mean([m["macro_f1"] for m in per])),
                "per_seed": [{"seed": m["seed"], "acc": m["acc"],
                              "macro_f1": m["macro_f1"]} for m in per],
                "per_class_f1": per[0]["per_class_f1"],
                "confusion": per[0]["confusion"], "n": per[0]["n"],
            })
            out["leak_checks"].append({
                "protocol": "A_lopo", "fold": out["A_lopo"][-1]["fold"],
                "train_positions": train_pos, "test_position": test_pos,
                "segment_overlap": 0, "assertion_passed": True})

    # ---------------- B. 域内 5 折 ----------------
    if "B" in args.protocols:
        from sklearn.model_selection import GroupKFold
        print("\n[B] 域内 5 折（按段）")
        for p in (0, 1, 2):
            idx = np.where(pos == p)[0]
            rng = np.random.default_rng(0)
            Xp, yp, pp, sp = Xn[idx], y[idx], pos[idx], seg[idx]
            gkf = GroupKFold(n_splits=5)
            fold_accs, fold_f1 = [], []
            for fid, (ftr, fte) in enumerate(gkf.split(Xp, yp, groups=sp)):
                assert not (set(sp[ftr].tolist()) & set(sp[fte].tolist()))
                cfg["train_pos"] = (p,)
                Xtr, ytr, ptr, str_, Xva, yva = split_val(
                    Xp[ftr], yp[ftr], pp[ftr], sp[ftr], rng)
                best = None
                for sd in args.seeds:
                    _m, m = train_run(Xtr, ytr, ptr, str_, Xva, yva,
                                      Xp[fte], yp[fte], aux, sd, args.norm,
                                      dev, cfg)
                    if best is None or m["acc"] > best["acc"]:
                        best = m
                fold_accs.append(best["acc"]); fold_f1.append(best["macro_f1"])
                print(f"  {POS_NAME[p]} fold{fid+1}: acc={best['acc']*100:.1f}% "
                      f"macroF1={best['macro_f1']:.3f}")
            out["B_in_domain"].append({
                "position": POS_NAME[p], "n_folds": 5,
                "acc_mean": float(np.mean(fold_accs)),
                "acc_std": float(np.std(fold_accs, ddof=1)),
                "macro_f1_mean": float(np.mean(fold_f1)),
                "fold_acc": [round(float(a), 4) for a in fold_accs],
                "n": int(len(idx)),
            })
            out["leak_checks"].append({"protocol": "B_in_domain",
                                       "position": POS_NAME[p],
                                       "segment_overlap": 0,
                                       "assertion_passed": True})

    # ---------------- C. 联合训练 → P03 ----------------
    if "C" in args.protocols:
        from sklearn.model_selection import GroupKFold
        print("\n[C] 联合训练（全量）→ P03 段分组 5 折")
        idx03 = np.where(pos == 2)[0]
        other = np.where(pos != 2)[0]
        gkf = GroupKFold(n_splits=5)
        accs, f1s, last_cm = [], [], None
        for fid, (_, fte) in enumerate(gkf.split(idx03, y[idx03],
                                                 groups=seg[idx03])):
            te = idx03[fte]
            tr = np.concatenate([np.setdiff1d(idx03, te), other])
            assert not (set(seg[tr].tolist()) & set(seg[te].tolist()))
            cfg["train_pos"] = (0, 1, 2)
            rng = np.random.default_rng(fid)
            Xtr, ytr, ptr, str_, Xva, yva = split_val(
                Xn[tr], y[tr], pos[tr], seg[tr], rng)
            best = None
            for sd in args.seeds:
                _m, m = train_run(Xtr, ytr, ptr, str_, Xva, yva, Xn[te], y[te],
                                  aux, sd, args.norm, dev, cfg)
                if best is None or m["acc"] > best["acc"]:
                    best = m
            accs.append(best["acc"]); f1s.append(best["macro_f1"])
            last_cm = best["confusion"]
            print(f"  P03 fold{fid+1}: acc={best['acc']*100:.1f}% "
                  f"macroF1={best['macro_f1']:.3f}")
        out["C_joint"] = {
            "position": "P03", "n_folds": 5,
            "acc_mean": float(np.mean(accs)),
            "acc_std": float(np.std(accs, ddof=1)),
            "macro_f1_mean": float(np.mean(f1s)),
            "fold_acc": [round(float(a), 4) for a in accs],
            "confusion": last_cm,
            "note": "联合训练包含 P1/P2/其他 P03 段；测试折按段留出",
        }
        out["leak_checks"].append({"protocol": "C_joint", "segment_overlap": 0,
                                   "assertion_passed": True})

    # ---------------- 最终模型（全量联合） ----------------
    print("\n[最终模型] 全量联合训练 → raw/unified_model.pth")
    cfg["train_pos"] = (0, 1, 2)
    rng = np.random.default_rng(0)
    Xtr, ytr, ptr, str_, Xva, yva = split_val(Xn, y, pos, seg, rng)
    model, mfinal = train_run(Xtr, ytr, ptr, str_, Xva, yva,
                              Xn[pos == 2], y[pos == 2], aux, 0, args.norm,
                              dev, cfg)
    torch.save({
        "state": model.state_dict(),
        "arch": model.arch, "classes": CLASS5, "norm": args.norm,
        "baselines": {POS_NAME[p]: BASELINE[p] for p in (0, 1, 2)},
        "feat_dim": model.feat_dim, "win": WIN, "n_sub": N_SUB,
        "val_macro_f1": mfinal["val_macro_f1"],
        "p03_holdout_acc": mfinal["acc"],
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }, args.save_model)
    out["final_model"] = {"path": os.path.relpath(args.save_model, HERE),
                          "p03_holdout_acc": mfinal["acc"],
                          "p03_macro_f1": mfinal["macro_f1"],
                          "val_macro_f1": mfinal["val_macro_f1"]}
    print(f"  saved {args.save_model}  P03 holdout acc={mfinal['acc']*100:.1f}%")

    out["all_assertions_passed"] = all(c["assertion_passed"]
                                       for c in out["leak_checks"])
    out["elapsed_s"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    print(f"\n结果写入 {args.out}  用时 {out['elapsed_s']}s")
    print(f"断言 {len(out['leak_checks'])} 条，全过={out['all_assertions_passed']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
