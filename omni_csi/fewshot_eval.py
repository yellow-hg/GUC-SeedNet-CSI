# -*- coding: utf-8 -*-
"""少样本目标校准：冻结编码器，用每类 K 段目标标注拟合线性头，评估剩余段。

这是部署路径：零样本跨数据集不行时，录 K 段/类，重拟合头。
"""
import argparse
import json

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

from omni_csi.data import load_corpus, make_input
from omni_csi.ontology import CLASSES, COMMON4_IDX, DATASETS
from omni_csi.run_eval import load_model


@torch.no_grad()
def segment_embeddings(model, corpus, segs, device="cuda"):
    seg2 = corpus.seg_to_idx()
    Z, L, Y = [], [], []
    for s in segs:
        idx = np.asarray(seg2[s])
        x = make_input(corpus.X[idx], corpus.k_real, train=False,
                       channels=getattr(model, "in_ch", 4)).to(device)
        out = model(x)
        z = out["embed"].mean(0).cpu().numpy()
        lg = out["logits"].mean(0).cpu().numpy()
        Z.append(z); L.append(lg); Y.append(corpus.seg_label()[s])
    return np.stack(Z), np.stack(L), np.array(Y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--common4", action="store_true")
    ap.add_argument("--ks", default="0,1,2,5,10")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ckpt = load_model(args.ckpt, device)
    c = load_corpus(args.dataset)
    allowed = COMMON4_IDX if args.common4 else [CLASSES.index(x) for x in DATASETS[args.dataset]["classes"]]
    segs = ckpt["splits"][args.dataset][2]
    lab = c.seg_label()
    segs = [s for s in segs if lab[s] in allowed]
    Z, L, Y = segment_embeddings(model, c, segs, device)

    # 每个类别的索引
    by_class = {k: np.where(Y == k)[0] for k in allowed}
    rng = np.random.default_rng(0)
    out = {"dataset": args.dataset, "common4": args.common4, "n_seg": len(Y), "results": {}}
    for K in [int(x) for x in args.ks.split(",")]:
        accs, f1s = [], []
        for rep in range(args.reps):
            calib, test = [], []
            for k, ids in by_class.items():
                ids = ids.copy(); rng.shuffle(ids)
                kk = min(K, max(0, len(ids) - 1))
                calib.extend(ids[:kk]); test.extend(ids[kk:])
            test = np.array(test)
            if K == 0 or not calib:
                Lm = L.copy()
                Lm[:, [i for i in range(L.shape[1]) if i not in allowed]] = -1e9
                pred = Lm[test].argmax(1)
            else:
                sc = StandardScaler().fit(Z[np.array(calib)])
                clf = LogisticRegression(max_iter=2000, C=1.0)
                clf.fit(sc.transform(Z[np.array(calib)]), Y[np.array(calib)])
                pred = clf.predict(sc.transform(Z[test]))
            accs.append(accuracy_score(Y[test], pred))
            f1s.append(f1_score(Y[test], pred, labels=allowed, average="macro", zero_division=0))
        out["results"][str(K)] = {
            "acc_mean": float(np.mean(accs)), "acc_std": float(np.std(accs, ddof=1)),
            "f1_mean": float(np.mean(f1s)), "f1_std": float(np.std(f1s, ddof=1)),
            "n_test_mean": float(np.mean([len(Y) - sum(min(K, max(0, len(v) - 1)) for v in by_class.values())])),
        }
        print(f"K={K:2d}  acc={np.mean(accs):.4f}±{np.std(accs, ddof=1):.4f}  macroF1={np.mean(f1s):.4f}")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print("saved", args.out)


if __name__ == "__main__":
    main()
