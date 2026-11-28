# -*- coding: utf-8 -*-
r"""
build_onsite_head.py —— 用 P03 现场数据训练"现场头"（embedding 复用，不动骨干）

数据：raw/capture/20261119/S01/R01/P03/**/segment_*.csv
      文件名末段即标签（empty/sit/walk/stand/run；stand→sit）
特征：seednet_final.pth 的 128 维对比嵌入（F.normalize 后）
协议：GroupKFold(5) by segment（同段窗口绝不跨折）
产出：raw/onsite_head_P03.npz
      {coef, intercept, classes, feature="embedding128", source="seednet_final",
       created, protocol, acc, centroids, emb_mu, emb_var, mahal_threshold,
       active_baseline, ...}

用法：
  python build_onsite_head.py
  python build_onsite_head.py --csv-root raw/capture/20261119 --out raw/onsite_head_P03.npz
"""
import argparse
import glob
import json
import os
import re
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from unified_dataset import UNIFIED_CN, U2I, WIN, N_SUB, csibench_norm  # noqa: E402

LABEL_ALIASES = {"stand": "sit", "standing": "sit", "sit_down": "sit"}


def parse_label(path):
    base = os.path.basename(path)
    m = re.search(r"segment_\d+_([A-Za-z_]+)\.csv$", base)
    if not m:
        return None
    lab = m.group(1).lower()
    return LABEL_ALIASES.get(lab, lab)


def list_p03(root):
    files = sorted(glob.glob(os.path.join(root, "**", "segment_*.csv"),
                             recursive=True))
    out = []
    for f in files:
        lab = parse_label(f)
        if lab is None or lab not in U2I:
            continue
        # 段 id = 相对文件路径（每个 segment_*.csv 是一段，窗口同组）
        seg = os.path.relpath(f, root)
        out.append((f, lab, seg))
    return out


def load_windows(files, stride=None):
    """读 CSV → 窗口 [N,WIN,N_SUB]，返回 X, y, seg_ids, raw_stats。"""
    from csi_io import load_csi_csv
    stride = stride or WIN
    X, y, segs, stats = [], [], [], []
    for path, lab, seg in files:
        try:
            _ts, _rssi, amp, _phase = load_csi_csv(path)
        except Exception as e:
            print(f"  !! 读取失败 {os.path.basename(path)}: {e}")
            continue
        a = np.asarray(amp, np.float32)
        if a.ndim != 2:
            continue
        if a.shape[1] > N_SUB:
            a = a[:, :N_SUB]
        elif a.shape[1] < N_SUB:
            from unified_dataset import pad_subcarriers
            a = pad_subcarriers(a)
        n = (len(a) - WIN) // stride + 1
        for k in range(max(0, n)):
            w = a[k * stride:k * stride + WIN]
            if w.shape != (WIN, N_SUB):
                continue
            X.append(w)
            y.append(U2I[lab])
            segs.append(seg)
            # 活跃子载波：时间维标准差超过阈值（相对量）的子载波数
            sd = w.std(axis=0)
            stats.append(int((sd > max(1e-4, 0.02 * float(w.mean() + 1e-6))).sum()))
    return (np.stack(X) if X else np.zeros((0, WIN, N_SUB), np.float32),
            np.array(y, np.int64), np.array(segs), np.array(stats, np.int64))


def load_model(path):
    import torch
    from cnn_model import CSICNN
    ck = torch.load(path, map_location="cpu", weights_only=False)
    arch = ck.get("arch", "cnn")
    st = ck["state"]
    key = next((k for k in st if k.endswith("domain_head.3.weight")), None)
    n_domain = int(st[key].shape[0]) if key is not None else 12
    base = dict(n_sub=int(ck.get("n_sub", N_SUB)),
                window=int(ck.get("win", WIN)), n_class=len(UNIFIED_CN))
    if arch == "seednet":
        from seednet_model import SeedNet
        net = SeedNet(n_coarse=3, n_domain=n_domain, **base)
    elif arch == "riseednet":
        from riseednet_model import RuSeedNet
        net = RuSeedNet(n_coarse=3, n_domain=n_domain, **base)
    else:
        net = CSICNN(n_coarse=3, n_domain=n_domain, **base)
    net.load_state_dict(st, strict=False)
    return net, arch, ck


def embed(net, X, dev="cuda", bs=128):
    import torch
    net.to(dev).eval()
    embs = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            b = X[i:i + bs]
            x = np.stack([csibench_norm(a.astype(np.float32)) for a in b])
            t = torch.from_numpy(x).unsqueeze(1).permute(0, 1, 3, 2).to(dev)
            out = net(t)
            embs.append(out["embed"].float().cpu().numpy())
    return np.concatenate(embs, axis=0) if embs else np.zeros((0, 128), np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv-root", default=os.path.join(
        HERE, "raw", "capture", "20261119"))
    ap.add_argument("--model", default=os.path.join(HERE, "raw", "seednet_final.pth"))
    ap.add_argument("--out", default=os.path.join(HERE, "raw", "onsite_head_P03.npz"))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    t0 = time.time()
    files = list_p03(args.csv_root)
    print(f"P03 段：{len(files)}（目录 {args.csv_root}）")
    X, y, segs, act = load_windows(files)
    print(f"窗口：{X.shape}  类别计数：{np.bincount(y).tolist()}  "
          f"段数 {len(set(segs.tolist()))}")
    if len(X) == 0:
        raise SystemExit("没有可用窗口")

    net, arch, ck = load_model(args.model)
    print(f"模型：{os.path.basename(args.model)} arch={arch} "
          f"T={ck.get('temperature')}")
    E = embed(net, X, args.device)
    print(f"嵌入：{E.shape}  |e|≈{np.linalg.norm(E, axis=1).mean():.3f}")

    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    classes = np.array([UNIFIED_CN[i] for i in sorted(set(y.tolist()))])

    def make_clf():
        # 标准化 + 多项逻辑回归（线性头，不动骨干）；C=1 为先验默认，不做调参挑选
        return make_pipeline(StandardScaler(),
                             LogisticRegression(max_iter=3000, C=1.0, n_jobs=-1))

    gkf = GroupKFold(n_splits=args.folds)
    oof = np.full(len(y), -1, dtype=np.int64)
    fold_acc = []
    for fid, (tr, te) in enumerate(gkf.split(E, y, groups=segs)):
        clf = make_clf()
        clf.fit(E[tr], y[tr])
        pred = clf.predict(E[te])
        oof[te] = pred
        a = float((pred == y[te]).mean())
        fold_acc.append(a)
        print(f"  fold{fid + 1}: n_tr={len(tr)} n_te={len(te)} acc={a * 100:.1f}%")
    acc = float((oof == y).mean())

    # 全量重训最终头（部署用；评估用上面的 OOF）
    pipe = make_clf()
    pipe.fit(E, y)
    sc = pipe.named_steps["standardscaler"]
    lr = pipe.named_steps["logisticregression"]
    # 把标准化折进线性头：logits = e @ coef_eff.T + intercept_eff
    scale = np.asarray(sc.scale_, np.float32)
    mean = np.asarray(sc.mean_, np.float32)
    coef = (np.asarray(lr.coef_, np.float32) / scale[None, :])
    intercept = (np.asarray(lr.intercept_, np.float32)
                 - (mean / scale) @ np.asarray(lr.coef_, np.float32).T)

    # 类质心（单位化）+ 嵌入分布（对角马氏）
    centro = np.stack([E[y == c].mean(axis=0) for c in sorted(set(y.tolist()))])
    centro = centro / (np.linalg.norm(centro, axis=1, keepdims=True) + 1e-9)
    mu = E.mean(axis=0)
    var = np.maximum(E.var(axis=0), 1e-8)
    d2 = ((E - mu) ** 2 / var).sum(axis=1)
    mahal_thr = float(np.percentile(np.sqrt(d2), 99.0))

    meta = {
        "coef": coef, "intercept": intercept,
        "classes": classes,
        "class_indices": np.array([int(np.where(np.array(UNIFIED_CN) == c)[0][0])
                                   for c in classes], np.int64),
        "feature": np.array("embedding128"),
        "source": np.array(os.path.basename(args.model)),
        "created": np.array(time.strftime("%Y-%m-%d %H:%M:%S")),
        "protocol": np.array(f"GroupKFold({args.folds}) by segment; "
                             "stand merged into sit; P03 position"),
        "acc": np.array(acc, np.float32),
        "fold_acc": np.array(fold_acc, np.float32),
        "n_windows": np.array(len(y), np.int64),
        "n_segments": np.array(len(set(segs.tolist())), np.int64),
        "class_counts": np.array([int((y == c).sum())
                                  for c in sorted(set(y.tolist()))], np.int64),
        "centroids": centro.astype(np.float32),
        "emb_mu": mu.astype(np.float32),
        "emb_var": var.astype(np.float32),
        "mahal_threshold": np.array(mahal_thr, np.float32),
        "cosine_threshold": np.array(0.35, np.float32),
        # 参考嵌入集 + 校准阈值：质心余弦(0.35)与全局马氏在此模型上过松
        # （白噪声也达 0.79 / mahal 21.4 < p99 25.7）；LOO 参考相似度 min=0.973
        "emb_ref": (E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
                    ).astype(np.float32),
        "ref_sim_threshold": np.array(0.95, np.float32),
        "scaler_mean": mean, "scaler_scale": scale,
        "legacy_reference_acc": np.array(0.8867256637168142, np.float32),
        "legacy_note": np.array("旧记录 88.7% 来自不同窗口切分/未标准化；"
                                "本文件 acc 为本次 GroupKFold(5) 实测"),
        "active_baseline": np.array(float(np.median(act)), np.float32),
        "active_tol": np.array(0.25, np.float32),
        "amp_baseline": np.array(9.15, np.float32),
    }
    np.savez(args.out, **meta)
    print(f"\nOOF 准确率 {acc * 100:.2f}%  折均值 "
          f"{np.mean(fold_acc) * 100:.2f}% ± {np.std(fold_acc) * 100:.2f}%")
    print(f"类：{classes.tolist()}  计数 {meta['class_counts'].tolist()}")
    print(f"活跃子载波基线 {meta['active_baseline']}；马氏阈值 {mahal_thr:.2f}")
    print(f"已写 {args.out}  用时 {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
