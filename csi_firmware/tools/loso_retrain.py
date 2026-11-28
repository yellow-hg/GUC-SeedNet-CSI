#!/usr/bin/env python3
"""严格 LOSO：**每个折重训骨干**，受试者完全不出现在骨干的任何训练数据里。

与 loso_own_corpus.py 的区别：
  · 那个用冻结骨干（该骨干见过全部 6 人）→ 结果偏乐观
  · 本脚本每折从零训练骨干 → 严格的留一受试者

输出：raw/loso_retrained.json
"""
from __future__ import annotations
import glob, json, os, sys, time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, r"F:\newwork\csi_firmware\tools")
from seednet_model import SeedNet  # noqa: E402

RAW = Path(r"F:\newwork\csi_firmware\tools\raw")
WIN, STRIDE = 200, 100
N_CLASS = 8
DEV = "cuda" if torch.cuda.is_available() else "cpu"
PER_NONFALL, PER_FALL = 5, 10
LABELS = ["empty", "walk", "run", "turn", "jump", "wave", "squat", "fall"]


def subject_of(tag, idx):
    per = PER_FALL if tag == "fall" else PER_NONFALL
    return (idx - 1) // per + 1


def load_one(path):
    """用项目自带 loader 读 CSV → 幅度 → 2× 抽取 → 窗 → 逐时刻功率归一化。"""
    from csi_io import load_csi_csv
    try:
        ts, rssi, amp, ph = load_csi_csv(path)
    except Exception:
        return None
    if amp is None or len(amp) < WIN:
        return None
    A = np.asarray(amp, np.float64)[::2]
    wins = []
    for s0 in range(0, len(A) - WIN, STRIDE):
        w = A[s0:s0 + WIN]
        p2 = w ** 2
        den = p2.sum(1, keepdims=True) + 1e-12
        wins.append((p2 / den).T.astype(np.float32))
    return np.stack(wins) if wins else None


def build():
    files = sorted(glob.glob(str(RAW / "p[12]_*.csv")))
    Xs, ys, ss = [], [], []
    t0 = time.time()
    for i, f in enumerate(files):
        base = os.path.basename(f)[:-4].split("_")
        if len(base) != 3:
            continue
        tag = base[1]
        if tag not in LABELS:
            continue
        w = load_one(f)
        if w is None:
            continue
        Xs.append(w)
        ys += [LABELS.index(tag)] * len(w)
        ss += [subject_of(tag, int(base[2]))] * len(w)
        if (i + 1) % 100 == 0:
            print(f"    载入 {i+1}/{len(files)}  ({time.time()-t0:.0f}s)", flush=True)
    X = np.concatenate(Xs)[:, None, :, :]
    return X, np.array(ys), np.array(ss)


def train_fold(Xtr, ytr, epochs=28, bs=64, lr=2e-3, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    net = SeedNet(n_sub=64, window=WIN, n_class=N_CLASS).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=2e-2)
    ce = nn.CrossEntropyLoss(label_smoothing=0.05)
    n = len(Xtr)
    for ep in range(epochs):
        net.train()
        perm = np.random.permutation(n)
        tot = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            xb = torch.from_numpy(Xtr[idx]).to(DEV)
            yb = torch.from_numpy(ytr[idx]).long().to(DEV)
            out = net(xb)
            loss = ce(out["act"], yb)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss) * len(idx)
        if (ep + 1) % 7 == 0:
            print(f"      ep{ep+1}/{epochs} loss={tot/n:.4f}", flush=True)
    return net


@torch.no_grad()
def embed(net, X, bs=256):
    net.eval()
    out = []
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(X[i:i + bs]).to(DEV)
        out.append(net(xb)["embed"].cpu().numpy())
    return np.concatenate(out)


def main():
    print("载入数据…", flush=True)
    X, y, s = build()
    print(f"  窗口 {len(X)} | 受试者 {sorted(set(s.tolist()))}", flush=True)

    res = {"protocol": "strict LOSO, backbone retrained per fold", "folds": [],
           "n_windows": int(len(X))}
    for k in sorted(set(s.tolist())):
        t0 = time.time()
        tr, te = s != k, s == k
        print(f"\n折 {k}: 训练窗 {tr.sum()} / 测试窗 {te.sum()}", flush=True)
        net = train_fold(X[tr], y[tr], seed=100 + k)
        Etr, Ete = embed(net, X[tr]), embed(net, X[te])
        mu, sd = Etr.mean(0), Etr.std(0) + 1e-8
        clf = LogisticRegression(max_iter=2000, C=1.0).fit((Etr - mu) / sd, y[tr])
        pred = clf.predict((Ete - mu) / sd)
        acc = accuracy_score(y[te], pred)
        f1 = f1_score(y[te], pred, average="macro", zero_division=0)
        res["folds"].append({"held_out": int(k), "n_test": int(te.sum()),
                             "acc": round(float(acc), 4), "macro_f1": round(float(f1), 4),
                             "seconds": round(time.time() - t0, 1)})
        print(f"  → 窗级 acc={acc*100:.2f}%  macroF1={f1:.3f}  ({time.time()-t0:.0f}s)", flush=True)
        torch.save({"state": net.state_dict(), "fold": int(k)},
                   str(RAW / f"loso_retrained_fold{k}.pth"))

    accs = [f["acc"] for f in res["folds"]]
    res["mean_acc"] = round(float(np.mean(accs)), 4)
    res["std_acc"] = round(float(np.std(accs)), 4)
    res["mean_f1"] = round(float(np.mean([f["macro_f1"] for f in res["folds"]])), 4)
    out = RAW / "loso_retrained.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== 严格 LOSO：{res['mean_acc']*100:.2f}% ± {res['std_acc']*100:.2f}% ===")
    print(f"已写 {out}")


if __name__ == "__main__":
    main()
