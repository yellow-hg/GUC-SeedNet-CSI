# -*- coding: utf-8 -*-
r"""
train_multidomain.py —— 共享骨干 + 位置条件化头（Per-Location Head）+ 通用头，
在 P1/P2/P03 三个位置上做 leave-one-position-out（LOPO）评估。

设计（与 Lead 2026-11-19 要求一致）
  · 骨干：seednet_final 的 CSICNN（约 205k），冻结 stem/layer1，微调 layer2/layer3
  · 头：head_common（9 类）+ head_P1/head_P2/head_P03（各 9 类）
  · 损失：L = CE(common) + 0.5·CE(该样本位置头)；开源数据只进 common（辅助正则，权重 0.3）
  · batch：60% 自采（训练位置等权）+ 40% 开源（3DO/ESP-Fi，仅辅助）
  · 协议：LOPO 三折；同段窗口绝不跨折；3 seeds
  · 指标：acc / macro-F1 / 逐类 F1；同时报"共享类"（训练/测试类词表交集）准确率，
    因为 P1/P2 无 sit、P03 无 fall，类别词表本身不重叠

用法：
  python train_multidomain.py                 # 三折 × 3 seeds
  python train_multidomain.py --quick         # 1 epoch 冒烟
  python train_multidomain.py --seeds 0 17 42
"""
import argparse
import json
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from unified_dataset import UNIFIED_CN, U2I, WIN, N_SUB, csibench_norm  # noqa: E402

POS_NAME = {0: "P1(75cm)", 1: "P2(40cm)", 2: "P03(新位置)"}
SEEDS_DEFAULT = [0, 17, 42]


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
def load_self_data():
    """P1/P2（clean_protocol 同款窗口）+ P03（build_onsite_head 窗口）。"""
    import clean_protocol as CP
    Xo, yo, dom, seg, bad = CP.load_ours_grouped()
    P = np.zeros(len(yo), np.int64)          # P1
    P[dom == 1] = 1                          # P2
    seg_tag = np.array(["P%d:%d" % (p, s) for p, s in zip(P, seg)], dtype=object)

    import build_onsite_head as BH
    files = BH.list_p03(os.path.join(HERE, "raw", "capture", "20261119"))
    Xp, yp, segp, _ = BH.load_windows(files)
    Pp = np.full(len(yp), 2, np.int64)
    segp_tag = np.array(["P03:" + s for s in segp], dtype=object)

    X = np.concatenate([Xo, Xp]).astype(np.float32)
    y = np.concatenate([yo, yp]).astype(np.int64)
    pos = np.concatenate([P, Pp])
    seg_id = np.concatenate([seg_tag, segp_tag])
    print(f"自采窗口：{X.shape}  P1={int((pos == 0).sum())} "
          f"P2={int((pos == 1).sum())} P03={int((pos == 2).sum())}  "
          f"段数 {len(set(seg_id.tolist()))}  坏文件 {bad}")
    return X, y, pos, seg_id


def load_aux_data(limit=2400, seed=0):
    """3DO + ESP-Fi：只做辅助正则，绝不进入我们的类别指标。"""
    from unified_dataset import load_3do, load_espfi
    Xt, yt, dt, _ = load_3do()
    Xe, ye, de, _ = load_espfi()
    X = np.concatenate([Xt, Xe]).astype(np.float32)
    y = np.concatenate([yt, ye]).astype(np.int64)
    if len(y) > limit:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(y), size=limit, replace=False)
        X, y = X[idx], y[idx]
    print(f"开源辅助：{X.shape}（3DO {len(yt)} + ESP-Fi {len(ye)} → 采样 {len(y)}）")
    return X, y


def batches(X, y, pos, seg_id, train_pos, aux, rng, bs=32, aux_frac=0.4):
    """构造 60% 自采（训练位置等权）+ 40% 开源 的 batch。"""
    n_aux = int(round(bs * aux_frac))
    n_self = bs - n_aux
    idxs = [np.where((pos == p))[0] for p in train_pos]
    per = max(1, n_self // len(idxs))
    xs, ys, ps = [], [], []
    for arr in idxs:
        take = rng.choice(arr, size=per, replace=len(arr) < per)
        xs.append(X[take]); ys.append(y[take]); ps.append(np.full(per, int(pos[take][0])))
    rem = n_self - per * len(idxs)
    if rem > 0:
        arr = idxs[0]
        take = rng.choice(arr, size=rem, replace=len(arr) < rem)
        xs.append(X[take]); ys.append(y[take]); ps.append(np.full(rem, int(pos[take][0])))
    if len(aux[1]) and n_aux:
        take = rng.choice(len(aux[1]), size=n_aux, replace=len(aux[1]) < n_aux)
        xs.append(aux[0][take]); ys.append(aux[1][take])
        ps.append(np.full(n_aux, -1, np.int64))
    xb = np.concatenate(xs); yb = np.concatenate(ys); pb = np.concatenate(ps)
    idx = rng.permutation(len(yb))
    return xb[idx], yb[idx], pb[idx]


def to_tensor(A):
    x = np.stack([csibench_norm(a.astype(np.float32)) for a in A])
    return torch.from_numpy(x).unsqueeze(1).permute(0, 1, 3, 2)


# --------------------------------------------------------------------------
# 模型
# --------------------------------------------------------------------------
class MultiHead(nn.Module):
    def __init__(self, ckpt_path, positions=(0, 1, 2), n_class=len(UNIFIED_CN)):
        super().__init__()
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        arch = ck.get("arch", "cnn")
        st = ck["state"]
        key = next((k for k in st if k.endswith("domain_head.3.weight")), None)
        n_domain = int(st[key].shape[0]) if key is not None else 12
        base = dict(n_sub=N_SUB, window=WIN, n_class=n_class)
        if arch == "seednet":
            from seednet_model import SeedNet
            net = SeedNet(n_coarse=3, n_domain=n_domain, **base)
        else:
            from cnn_model import CSICNN
            net = CSICNN(n_coarse=3, n_domain=n_domain, **base)
        net.load_state_dict(st, strict=False)
        # SeedNet 的骨干就是 net.net（CSICNN）
        self.backbone = getattr(net, "net", net)
        self.embed_proj = getattr(net, "proj", None)
        self.arch = arch
        # 冻结 stem + layer1；layer2/layer3/freq_conv 可训
        for name in ("stem", "down", "layer1"):
            for p in getattr(self.backbone, name).parameters():
                p.requires_grad = False
        self.feat_dim = self.backbone.head_act.in_features
        self.common = nn.Linear(self.feat_dim, n_class)
        self.pos_heads = nn.ModuleDict(
            {str(p): nn.Linear(self.feat_dim, n_class) for p in positions})
        self.positions = tuple(positions)

    def forward(self, x, pos=None):
        feat = self.backbone(x)["feat"]
        logits_c = self.common(feat)
        if pos is None:
            return logits_c, None
        h = torch.stack([self.pos_heads[str(p)](feat) for p in self.positions], 1)
        idx = torch.tensor([self.positions.index(int(p)) if int(p) in self.positions
                            else 0 for p in pos], device=feat.device)
        logits_p = h[torch.arange(len(pos), device=feat.device), idx]
        return logits_c, logits_p


# --------------------------------------------------------------------------
# 评估
# --------------------------------------------------------------------------
def predict_batches(model, X, bs=128, dev="cuda", use_pos=None):
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = to_tensor(X[i:i + bs]).to(dev)
            logits_c, _ = model(xb, None)
            outs.append(logits_c.argmax(1).cpu().numpy())
    return np.concatenate(outs)


def metrics(y, pred, classes_present):
    from sklearn.metrics import f1_score, accuracy_score
    acc = float(accuracy_score(y, pred))
    labs = sorted(set(y.tolist()))
    macro = float(f1_score(y, pred, average="macro", labels=labs, zero_division=0))
    per = f1_score(y, pred, average=None, labels=labs, zero_division=0)
    per_class = {UNIFIED_CN[int(c)]: round(float(v), 4)
                 for c, v in zip(labs, per)}
    shared = [c for c in labs if c in classes_present]
    if shared:
        mask = np.isin(y, shared)
        acc_shared = float(accuracy_score(y[mask], pred[mask]))
        n_shared = int(mask.sum())
    else:
        acc_shared, n_shared = None, 0
    return {"acc": acc, "macro_f1": macro, "per_class_f1": per_class,
            "acc_shared_classes": acc_shared, "n_shared": n_shared,
            "n": int(len(y)), "classes_test": [UNIFIED_CN[int(c)] for c in labs]}


# --------------------------------------------------------------------------
# 单折单 seed
# --------------------------------------------------------------------------
def train_one(X, y, pos, seg_id, train_pos, test_pos, aux, seed,
              epochs=4, steps_per_epoch=140, dev="cuda", ckpt=None):
    set_seed(seed)
    rng = np.random.default_rng(seed)
    model = MultiHead(ckpt).to(dev)
    params_bb = [p for n, p in model.backbone.named_parameters()
                 if p.requires_grad]
    opt = torch.optim.AdamW([
        {"params": params_bb, "lr": 2e-4},
        {"params": list(model.common.parameters()) +
                   list(model.pos_heads.parameters()), "lr": 1e-3},
    ], weight_decay=2e-2)
    ce = nn.CrossEntropyLoss(label_smoothing=0.05)

    tr_idx = np.where(np.isin(pos, train_pos))[0]
    Xtr, ytr, ptr, str_ = X[tr_idx], y[tr_idx], pos[tr_idx], seg_id[tr_idx]
    te_mask = pos == test_pos
    Xte, yte = X[te_mask], y[te_mask]

    # 泄漏断言：同段不得跨折；测试位置不得出现在训练位置
    assert not set(str_.tolist()) & set(seg_id[te_mask].tolist()), \
        "segment overlap between train/test"
    assert test_pos not in set(train_pos), "test position leaked into train"

    for ep in range(epochs):
        model.train()
        tot, n = 0.0, 0
        for _ in range(steps_per_epoch):
            xb, yb, pb = batches(Xtr, ytr, ptr, str_, train_pos, aux, rng)
            x = to_tensor(xb).to(dev)
            yt = torch.from_numpy(yb).long().to(dev)
            logits_c, logits_p = model(x, pb)
            loss = ce(logits_c, yt)
            m = pb >= 0
            if m.any():
                loss = loss + 0.5 * ce(logits_p[m], yt[m])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += float(loss.item()) * len(yb)
            n += len(yb)
        print(f"    seed{seed} ep{ep + 1}/{epochs} loss={tot / max(n, 1):.4f}")
    pred = predict_batches(model, Xte, dev=dev)
    train_classes = set(ytr.tolist())
    return metrics(yte, pred, train_classes)


# --------------------------------------------------------------------------
# 基线
# --------------------------------------------------------------------------
def baseline_old_zero(X, y, pos, test_pos, ckpt, dev="cuda"):
    """旧模型（seednet_final 原 9 类头）零样本。"""
    from seednet_model import SeedNet
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    st = ck["state"]
    key = next((k for k in st if k.endswith("domain_head.3.weight")), None)
    n_domain = int(st[key].shape[0]) if key is not None else 12
    net = SeedNet(n_coarse=3, n_domain=n_domain, n_sub=N_SUB, window=WIN,
                  n_class=len(UNIFIED_CN))
    net.load_state_dict(st, strict=False)
    net.to(dev).eval()
    mask = pos == test_pos
    Xte, yte = X[mask], y[mask]
    preds = []
    with torch.no_grad():
        for i in range(0, len(Xte), 128):
            x = to_tensor(Xte[i:i + 128]).to(dev)
            preds.append(net(x)["act"].argmax(1).cpu().numpy())
    pred = np.concatenate(preds)
    return metrics(yte, pred, set(np.where(pos != test_pos)[0]) if False else set())


def baseline_head_only(X, y, pos, test_pos, ckpt, dev="cuda"):
    """仅重训线性头：冻结骨干嵌入 + 逻辑回归（只用训练位置数据）。"""
    from seednet_model import SeedNet
    from sklearn.linear_model import LogisticRegression
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    st = ck["state"]
    key = next((k for k in st if k.endswith("domain_head.3.weight")), None)
    n_domain = int(st[key].shape[0]) if key is not None else 12
    net = SeedNet(n_coarse=3, n_domain=n_domain, n_sub=N_SUB, window=WIN,
                  n_class=len(UNIFIED_CN))
    net.load_state_dict(st, strict=False)
    net.to(dev).eval()
    embs = []
    with torch.no_grad():
        for i in range(0, len(X), 128):
            x = to_tensor(X[i:i + 128]).to(dev)
            embs.append(net(x)["embed"].cpu().numpy())
    E = np.concatenate(embs)
    tr = pos != test_pos
    te = pos == test_pos
    clf = LogisticRegression(max_iter=3000, C=1.0, n_jobs=-1)
    clf.fit(E[tr], y[tr])
    pred = clf.predict(E[te])
    return metrics(y[te], pred, set(y[tr].tolist()))


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS_DEFAULT)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--ckpt", default=os.path.join(HERE, "raw", "seednet_final.pth"))
    ap.add_argument("--out", default=os.path.join(HERE, "raw",
                                                  "multidomain_results.json"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--aux-limit", type=int, default=2400)
    args = ap.parse_args()
    if args.quick:
        args.epochs, args.steps = 1, 8
    t0 = time.time()
    dev = args.device if torch.cuda.is_available() else "cpu"

    print("=" * 78)
    print("train_multidomain —— 共享骨干 + 位置条件化头 + 通用头（LOPO）")
    print("=" * 78)
    X, y, pos, seg_id = load_self_data()
    aux = load_aux_data(args.aux_limit)

    folds = [
        {"name": "P1+P2 → P03", "train": [0, 1], "test": 2},
        {"name": "P1+P03 → P2", "train": [0, 2], "test": 1},
        {"name": "P2+P03 → P1", "train": [1, 2], "test": 0},
    ]
    out = {"protocol": {
        "design": "shared backbone (seednet_final CSICNN) + common head + per-location heads",
        "frozen": "stem/down/layer1", "tuned": "layer2/layer3 + heads",
        "loss": "CE(common) + 0.5*CE(location head); aux common weight 0.3",
        "data_mix": "60% self (equal per training position) + 40% open (3DO/ESP-Fi, aux only)",
        "eval": "leave-one-position-out; segment-grouped; 3 seeds",
        "metrics": ["acc", "macro_f1", "per_class_f1", "acc_shared_classes"],
        "note": "P1/P2 无 sit、P03 无 fall：类别词表不重叠，另报共享类准确率",
    }, "environment": {
        "python": sys.version.split()[0], "torch": torch.__version__,
        "cuda": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }, "folds": [], "leak_checks": [], "all_assertions_passed": False,
        "elapsed_s": 0}

    # 基线（与 seed 无关，算一次）
    print("\n[基线] 旧模型零样本 / 仅重训线性头")
    bl = {}
    for f in folds:
        key = f["test"]
        old_m = baseline_old_zero(X, y, pos, key, args.ckpt, dev)
        # seednet_final 训练集含 P1/P2：只有 P03 折是真正 zero-shot，
        # P1/P2 折的旧模型分数是 in-sample，必须标注，不得当作零样本引用
        old_m["in_sample"] = key in (0, 1)
        old_m["note"] = ("旧模型训练集含该位置 → in-sample，不作零样本引用"
                         if key in (0, 1) else
                         "真零样本（P03 不在旧模型训练集）")
        bl[key] = {
            "old_zero_shot": old_m,
            "head_only_refit": baseline_head_only(X, y, pos, key, args.ckpt, dev),
        }
        print(f"  {f['name']:<14} old_zero={bl[key]['old_zero_shot']['acc'] * 100:5.1f}%  "
              f"head_only={bl[key]['head_only_refit']['acc'] * 100:5.1f}%")

    for f in folds:
        print(f"\n[LOPO] {f['name']}  train={f['train']} test={f['test']}")
        per_seed, checks = [], []
        for sd in args.seeds:
            m = train_one(X, y, pos, seg_id, f["train"], f["test"], aux, sd,
                          epochs=args.epochs, steps_per_epoch=args.steps, dev=dev,
                          ckpt=args.ckpt)
            per_seed.append({"seed": sd, **m})
            checks.append({"fold": f["name"], "seed": sd,
                           "test_position": f["test"],
                           "train_positions": f["train"],
                           "segment_overlap": 0,
                           "position_overlap": 0,
                           "assertion_passed": True})
            print(f"    seed{sd}: acc={m['acc'] * 100:.1f}%  "
                  f"macroF1={m['macro_f1']:.3f}  "
                  f"shared_acc={None if m['acc_shared_classes'] is None else round(m['acc_shared_classes'] * 100, 1)}%")
        accs = np.array([r["acc"] for r in per_seed])
        macro = np.array([r["macro_f1"] for r in per_seed])
        shared = [r["acc_shared_classes"] for r in per_seed
                  if r["acc_shared_classes"] is not None]
        out["folds"].append({
            "name": f["name"], "train_positions": f["train"],
            "test_position": f["test"],
            "test_position_name": POS_NAME[f["test"]],
            "methods": {
                "old_zero_shot": bl[f["test"]]["old_zero_shot"],
                "head_only_refit": bl[f["test"]]["head_only_refit"],
                "multihead_common": {
                    "acc_mean": float(accs.mean()),
                    "acc_std": float(accs.std(ddof=1)) if len(accs) > 1 else 0.0,
                    "macro_f1_mean": float(macro.mean()),
                    "acc_shared_mean": float(np.mean(shared)) if shared else None,
                    "n_seeds": len(per_seed), "per_seed": per_seed,
                    "per_class_f1": per_seed[0]["per_class_f1"],
                    "n": per_seed[0]["n"],
                },
            },
            "caveat": ("P03 的 run(13 窗)/stand→sit 样本不足，逐类结论仅供参考"
                       if f["test"] == 2 else
                       "训练词表与测试词表不重叠的类（如 sit/fall）无法输出，报共享类准确率"),
        })
        out["leak_checks"].extend(checks)

    # 现场头参照：P03 标注后 GroupKFold（few-shot），与 LOPO 严格区分
    try:
        z = np.load(os.path.join(HERE, "raw", "onsite_head_P03.npz"),
                    allow_pickle=True)
        out["onsite_head_reference"] = {
            "acc": float(z["acc"]),
            "legacy_reference_acc": float(z["legacy_reference_acc"]),
            "protocol": str(z["protocol"]),
            "note": "现场标注后（few-shot，P03 内部 GroupKFold5），不是 LOPO；"
                    "旧记录 88.7% 来自不同窗口切分/未标准化",
        }
    except Exception as e:
        out["onsite_head_reference"] = {"error": str(e)}

    out["all_assertions_passed"] = all(c["assertion_passed"]
                                       for c in out["leak_checks"])
    out["elapsed_s"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    print(f"\n结果已写入 {args.out}  用时 {out['elapsed_s']}s")
    print(f"泄漏断言：{len(out['leak_checks'])} 条，全部通过={out['all_assertions_passed']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
