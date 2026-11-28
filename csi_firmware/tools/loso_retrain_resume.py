#!/usr/bin/env python3
"""续跑 strict LOSO 的第 5、6 折，并汇总全部 6 折。"""
import json, sys, time
from pathlib import Path
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, r"F:\newwork\csi_firmware\tools")
import loso_retrain as L

RAW = Path(r"F:\newwork\csi_firmware\tools\raw")
# 已完成折（从原任务日志抄录）
KNOWN = {
    1: {"acc": 0.5914, "macro_f1": 0.556, "n_test": 815},
    2: {"acc": 0.7222, "macro_f1": 0.696, "n_test": 817},
    3: {"acc": 0.7855, "macro_f1": 0.773, "n_test": 811},
    4: {"acc": 0.7537, "macro_f1": 0.717, "n_test": 816},
}

def main():
    print("载入数据…", flush=True)
    X, y, s = L.build()
    print(f"  窗口 {len(X)}", flush=True)
    folds = []
    for k in sorted(KNOWN):
        folds.append({"held_out": k, **KNOWN[k]})

    for k in (5, 6):
        t0 = time.time()
        tr, te = s != k, s == k
        print(f"\n折 {k}: 训练 {tr.sum()} / 测试 {te.sum()}", flush=True)
        net = L.train_fold(X[tr], y[tr], seed=100 + k)
        Etr, Ete = L.embed(net, X[tr]), L.embed(net, X[te])
        mu, sd = Etr.mean(0), Etr.std(0) + 1e-8
        clf = LogisticRegression(max_iter=2000, C=1.0).fit((Etr - mu) / sd, y[tr])
        pred = clf.predict((Ete - mu) / sd)
        acc = accuracy_score(y[te], pred)
        f1 = f1_score(y[te], pred, average="macro", zero_division=0)
        print(f"  → {acc*100:.2f}%  macroF1={f1:.3f}  ({time.time()-t0:.0f}s)", flush=True)
        torch.save({"state": net.state_dict(), "fold": int(k)},
                   str(RAW / f"loso_retrained_fold{k}.pth"))
        folds.append({"held_out": int(k), "n_test": int(te.sum()),
                      "acc": round(float(acc), 4), "macro_f1": round(float(f1), 4)})

    folds.sort(key=lambda x: x["held_out"])
    accs = [f["acc"] for f in folds]
    res = {"protocol": "strict LOSO, backbone retrained per fold",
           "level": "window", "n_windows": int(len(X)),
           "folds": folds,
           "mean_acc": round(float(np.mean(accs)), 4),
           "std_acc": round(float(np.std(accs)), 4),
           "mean_f1": round(float(np.mean([f["macro_f1"] for f in folds])), 4)}
    out = RAW / "loso_retrained.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== 严格 LOSO（窗级）：{res['mean_acc']*100:.2f}% ± {res['std_acc']*100:.2f}% ===")
    for f in folds:
        print(f"  折{f['held_out']}: {f['acc']*100:.2f}%")
    print(f"已写 {out}")

if __name__ == "__main__":
    main()
