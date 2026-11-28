#!/usr/bin/env python3
"""用已保存的 6 个 LOSO checkpoint 计算**段级**严格 LOSO，与冻结骨干的 77.96% 可比。"""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, r"F:\newwork\csi_firmware\tools")
import loso_retrain as L
from seednet_model import SeedNet

RAW = Path(r"F:\newwork\csi_firmware\tools\raw")


def build_with_seg():
    """返回 X, y, subj, seg_id（seg_id 为每段的全局编号）。"""
    import glob, os
    files = sorted(glob.glob(str(RAW / "p[12]_*.csv")))
    Xs, ys, ss, gs = [], [], [], []
    for f in files:
        base = os.path.basename(f)[:-4].split("_")
        if len(base) != 3 or base[1] not in L.LABELS:
            continue
        w = L.load_one(f)
        if w is None:
            continue
        Xs.append(w)
        ys += [L.LABELS.index(base[1])] * len(w)
        ss += [L.subject_of(base[1], int(base[2]))] * len(w)
        gs += [f"{base[0]}_{base[1]}_{base[2]}"] * len(w)
    return np.concatenate(Xs)[:, None, :, :], np.array(ys), np.array(ss), np.array(gs)


def main():
    print("载入…", flush=True)
    X, y, s, g = build_with_seg()
    print(f"  窗 {len(X)} | 段 {len(set(g.tolist()))}", flush=True)

    out = {"protocol": "strict LOSO, backbone retrained per fold", "level": "segment", "folds": []}
    for k in range(1, 7):
        ck = RAW / f"loso_retrained_fold{k}.pth"
        if not ck.exists():
            print(f"  折{k}: 缺 checkpoint，跳过"); continue
        net = SeedNet(n_sub=64, window=L.WIN, n_class=L.N_CLASS).to(L.DEV)
        sd = torch.load(str(ck), map_location=L.DEV, weights_only=False)["state"]
        net.load_state_dict(sd)
        tr, te = s != k, s == k
        Etr, Ete = L.embed(net, X[tr]), L.embed(net, X[te])
        mu, sdv = Etr.mean(0), Etr.std(0) + 1e-8
        clf = LogisticRegression(max_iter=2000, C=1.0).fit((Etr - mu) / sdv, y[tr])
        P = clf.predict_proba((Ete - mu) / sdv)
        classes = list(clf.classes_)

        # 段级多数票（概率求和取最大）
        by = defaultdict(list)
        for i, seg in enumerate(g[te]):
            by[seg].append(i)
        truth = {seg: y[te][i] for i, seg in enumerate(g[te])}
        pred_seg, true_seg = [], []
        for seg, idxs in by.items():
            pred_seg.append(classes[int(np.argmax(P[idxs].sum(0)))])
            true_seg.append(truth[seg])
        acc = accuracy_score(true_seg, pred_seg)
        f1 = f1_score(true_seg, pred_seg, average="macro", zero_division=0)
        out["folds"].append({"held_out": k, "n_segments": len(by),
                             "acc": round(float(acc), 4), "macro_f1": round(float(f1), 4)})
        print(f"  折{k}: 段级 {acc*100:5.2f}%  ({len(by)} 段)", flush=True)

    a = [f["acc"] for f in out["folds"]]
    out["mean_acc"] = round(float(np.mean(a)), 4)
    out["std_acc"] = round(float(np.std(a)), 4)
    out["mean_f1"] = round(float(np.mean([f["macro_f1"] for f in out["folds"]])), 4)
    (RAW / "loso_retrained_segment.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== 严格 LOSO（段级）：{out['mean_acc']*100:.2f}% ± {out['std_acc']*100:.2f}% ===")


if __name__ == "__main__":
    main()
