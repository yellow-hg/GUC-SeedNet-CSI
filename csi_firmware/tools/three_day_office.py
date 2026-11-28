#!/usr/bin/env python3
"""重建 3DO 缓存并用冻结 SeedNet 做跨天评估。

标签（官方）：b=background/无人, w=walking/行走, s=sitting/坐, l=lying/躺
划分：Day1 训练 → Day2/Day3 测试（数据集官方设计）。
"""
from __future__ import annotations

import io
import json
import re
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

TOOLS = Path(r"F:\newwork\csi_firmware\tools")
RAW = TOOLS / "raw"
REF = Path(r"F:\newwork\refs")
sys.path.insert(0, str(TOOLS))

WIN, STRIDE, S = 200, 100, 52
LAB = {"b": "background", "w": "walk", "s": "sit", "l": "lie"}
PAT = re.compile(r"3DO/(d\d)/([bwsl])(\d+)/csiposreg_complex\.npy")
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def build():
    z = zipfile.ZipFile(REF / "3DO" / "3DO.zip")
    X, y, day, rec = [], [], [], []
    per = defaultdict(int)
    for name in sorted(z.namelist()):
        m = PAT.search(name)
        if not m:
            continue
        d, lab, idx = m.group(1), m.group(2), m.group(3)
        arr = np.load(io.BytesIO(z.open(name).read()), allow_pickle=True)
        amp = np.abs(arr).astype(np.float32)          # [T,52]
        T = amp.shape[0]
        k = 0
        for s0 in range(0, T - WIN + 1, STRIDE):
            w = amp[s0:s0 + WIN]
            if not np.isfinite(w).all() or w.mean() <= 0:
                continue
            w = w / (np.linalg.norm(w, axis=1, keepdims=True) + 1e-8)   # 逐时间戳归一化
            X.append(w); y.append(LAB[lab]); day.append(d); rec.append(f"{d}/{lab}{idx}")
            k += 1
        per[f"{d}/{lab}"] += k
    X = np.stack(X); y = np.array(y); day = np.array(day); rec = np.array(rec)
    print(f"窗口 {X.shape} | 类别 {sorted(set(y))} | 按天窗口数:",
          {d: int((day == d).sum()) for d in sorted(set(day))})
    print("按 (day,label) 窗口数:", dict(sorted(per.items())))
    np.savez(RAW / "3do_cache_v2.npz", X=X, y=y, day=day, rec=rec)
    return X, y, day, rec


def to_model_input(X):
    N = X.shape[0]
    out = np.zeros((N, 1, 64, WIN), np.float32)
    out[:, 0, :S, :] = np.transpose(X, (0, 2, 1))
    return out


def embed(X, net, bs=128):
    outs = []
    with torch.no_grad():
        for i in range(0, X.shape[0], bs):
            xb = torch.from_numpy(X[i:i + bs]).to(DEV)
            outs.append(net(xb)["embed"].cpu().numpy())
    return np.concatenate(outs)


def main():
    cache = RAW / "3do_cache_v2.npz"
    if cache.exists():
        z = np.load(str(cache), allow_pickle=True)
        X, y, day, rec = z["X"], z["y"], z["day"], z["rec"]
        print(f"复用缓存 {X.shape}")
    else:
        X, y, day, rec = build()

    from seednet_model import SeedNet  # noqa: E402
    net = SeedNet(n_sub=64, window=WIN, n_class=9, n_domain=13).to(DEV)
    ck = torch.load(str(RAW / "seednet_final.pth"), map_location=DEV, weights_only=False)
    state = ck.get("net", ck) if isinstance(ck, dict) else ck
    missing, _ = net.load_state_dict(state, strict=False)
    for nm in getattr(net, "lora", []) if isinstance(getattr(net, "lora", None), list) else []:
        pass
    try:
        net.lora.B.zero_()
    except Exception:
        pass
    net.eval()
    print("SeedNet 载入，missing:", len(missing))

    E = embed(to_model_input(X), net)
    print("嵌入:", E.shape)
    np.savez(RAW / "3do_embed_v2.npz", E=E, y=y, day=day, rec=rec)

    tr = day == "d1"
    mu, sd = E[tr].mean(0), E[tr].std(0) + 1e-8
    clf = LogisticRegression(max_iter=3000, C=1.0).fit((E[tr] - mu) / sd, y[tr])
    res = {}
    for d in ("d1", "d2", "d3"):
        m = day == d
        if m.sum() == 0:
            continue
        p = clf.predict((E[m] - mu) / sd)
        acc = accuracy_score(y[m], p)
        f1 = f1_score(y[m], p, average="macro")
        # 录制段级（每段多数投票）
        by = defaultdict(list)
        for r, t, q in zip(rec[m], y[m], p):
            by[r].append((t, q))
        seg_ok = sum(1 for v in by.values() if sum(1 for a, b in v if a == b) > len(v) / 2)
        res[d] = {"windows": int(m.sum()), "window_acc": round(acc * 100, 2),
                  "macro_f1": round(f1, 3), "recordings": len(by),
                  "recall_at_rec": round(seg_ok / len(by) * 100, 2)}
        print(f"  {d}: 窗 {m.sum()} | 窗级 {acc*100:.2f}% | 宏F1 {f1:.3f} | 段级(vote) {seg_ok}/{len(by)} = {seg_ok/len(by)*100:.1f}%")
    (RAW / "three_dataset_3do.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("已写 three_dataset_3do.json")


if __name__ == "__main__":
    main()
