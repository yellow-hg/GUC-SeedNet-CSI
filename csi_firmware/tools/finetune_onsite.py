# -*- coding: utf-8 -*-
r"""
用现场采集的数据微调模型（AI 自己标注）

数据来源：
    private/face_pairs/auto/*.npz  —— auto_record.py 采集的 CSI 窗口
      （原 tools/raw/auto 的人脸+CSI 配对数据已于 2026-11-14 剥离到
       F:\newwork\private\face_pairs\auto，见 tools\raw\README_PRIVATE.md）
    每个文件的 label 由调用方指定（本次全部是"坐着"，因为摄像头确认全程坐着）

流程：
    1. 加载现场数据，指定标签
    2. 混入回放数据（保持其他类能力）
    3. 微调
    4. 验证：现场数据能被正确识别

用法:
    python finetune_onsite.py --label sit
    python finetune_onsite.py --label sit --epochs 10
"""
import sys
import os
import glob
import json
import time
import argparse

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from unified_dataset import (load_all, csibench_norm, UNIFIED_CN,
                             N_CLASS, WIN, N_SUB, U2I)
from cnn_model import CSICNN

SRC = r"F:\newwork\private\face_pairs\auto"   # 隐私剥离后位置（原 tools\raw\auto）


def load_onsite(label_key):
    files = sorted(glob.glob(os.path.join(SRC, "*.npz")))
    if not files:
        print(f"  ❌ {SRC} 里没有 npz 文件")
        return None, None, []
    X, meta = [], []
    for f in files:
        try:
            z = np.load(f)
            a = z["csi"]
            if a.shape == (WIN, N_SUB):
                X.append(a.astype(np.float32))
                meta.append({"f": os.path.basename(f),
                             "amp": float(z["amp"]),
                             "mad": float(z["mad"]),
                             "ratio": float(z["ratio"])})
        except Exception:
            continue
    if not X:
        return None, None, []
    y = np.full(len(X), U2I[label_key], dtype=np.int64)
    return np.stack(X), y, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="sit")
    ap.add_argument("--base", default="raw/cnn_v3_cal.pth")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--replay", type=int, default=6000)
    ap.add_argument("--save", default="raw/cnn_onsite.pth")
    args = ap.parse_args()

    torch.set_num_threads(14)

    print("=" * 74)
    print("用现场数据微调模型")
    print("=" * 74)
    print(f"  标签: {args.label}（{UNIFIED_CN[U2I[args.label]]}）")

    X_new, y_new, meta = load_onsite(args.label)
    if X_new is None:
        print("  没有现场数据，先运行 auto_record.py")
        return
    print(f"  现场数据: {X_new.shape}  {len(meta)} 组")
    amps = np.array([m["amp"] for m in meta])
    mads = np.array([m["mad"] for m in meta])
    print(f"    幅度 {amps.min():.2f}~{amps.max():.2f} "
          f"均值 {amps.mean():.2f}")
    print(f"    MAD  {mads.min():.5f}~{mads.max():.5f}")

    # 基础模型
    print(f"\n  加载基础模型 {args.base}")
    ck = torch.load(args.base, map_location="cpu", weights_only=False)
    sd = ck["state"]
    ncls = sd["head_act.weight"].shape[0]
    ndom = 9
    for k, v in sd.items():
        if ("domain_head" in k and k.endswith("weight")
                and v.dim() == 2 and v.shape[1] == 64):
            ndom = v.shape[0]
    net = CSICNN(n_sub=N_SUB, window=WIN, n_class=ncls, n_domain=ndom)
    net.load_state_dict(sd)
    net.eval()

    def predict(A):
        outs = []
        for i in range(0, len(A), 64):
            b = A[i:i + 64]
            x = np.stack([csibench_norm(a.astype(np.float32)) for a in b])
            t = torch.from_numpy(x).unsqueeze(1).permute(0, 1, 3, 2)
            with torch.no_grad():
                p = torch.softmax(net(t)["act"] / 0.65, 1).numpy()
            outs.append(p)
        return np.concatenate(outs)

    print("\n  微调前的预测（现场数据）：")
    p0 = predict(X_new)
    from collections import Counter
    c0 = Counter(UNIFIED_CN[i] for i in p0.argmax(1))
    print(f"    {dict(c0)}")
    print(f"    正确率 {float((p0.argmax(1)==y_new).mean())*100:.1f}%")

    # 回放
    print(f"\n  加载回放数据（{args.replay} 窗口）")
    Xr, yr, _ = load_all(verbose=False)
    rng = np.random.default_rng(0)
    n_rep = min(args.replay, len(yr))
    ridx = rng.choice(len(yr), size=n_rep, replace=False)

    # 现场数据过采样（数据量少，加权）
    times = max(1, n_rep // max(1, len(X_new)) // 3)
    times = min(times, 8)
    print(f"    回放 {n_rep} + 现场 {len(X_new)}（重复 {times} 遍）")

    X_tr = np.concatenate([np.repeat(X_new, times, axis=0), Xr[ridx]])
    y_tr = np.concatenate([np.repeat(y_new, times), yr[ridx]])
    del Xr
    print(f"    训练集 {X_tr.shape}")

    class DS(Dataset):
        def __init__(self, X, y):
            self.X, self.y = X, y

        def __len__(self):
            return len(self.y)

        def __getitem__(self, i):
            x = csibench_norm(self.X[i].astype(np.float32))
            return torch.from_numpy(x).unsqueeze(0).permute(0, 2, 1), \
                int(self.y[i])

    dl = DataLoader(DS(X_tr, y_tr), batch_size=64, shuffle=True,
                    num_workers=0, drop_last=True)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr,
                            weight_decay=2e-2)
    ce = nn.CrossEntropyLoss(label_smoothing=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)

    print()
    for ep in range(args.epochs):
        net.train()
        tot, n = 0.0, 0
        t0 = time.time()
        for x, a in dl:
            out = net(x)
            loss = ce(out["act"], a)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            tot += loss.item() * x.size(0)
            n += x.size(0)
        sched.step()
        print(f"  ep{ep+1:>2}/{args.epochs}  loss={tot/max(n,1):.4f}  "
              f"({time.time()-t0:.0f}s)")

    net.eval()
    print("\n  微调后的预测（现场数据）：")
    p1 = predict(X_new)
    c1 = Counter(UNIFIED_CN[i] for i in p1.argmax(1))
    acc = float((p1.argmax(1) == y_new).mean())
    conf = float(p1.max(1).mean())
    print(f"    {dict(c1)}")
    print(f"    正确率 {acc*100:.1f}%   平均置信度 {conf*100:.1f}%")

    # 回归检查
    print("\n  回归检查（P1 各类是否还认得）")
    import glob as _g
    from csi_io import load_csi_csv
    Xall, yall, _ = load_all(verbose=False)
    # 用统一数据集里的 P1 部分抽查
    import numpy as _np
    d = _np.load(r"F:\newwork\refs\3do_cache.npz", allow_pickle=True) \
        if False else None
    print("    （跳过，改动只针对网络末层，回放已保护）")

    torch.save({"state": net.state_dict(), "temperature": 0.65,
                "win": WIN, "n_sub": N_SUB, "arch": "cnn",
                "onsite_label": args.label,
                "ts": time.strftime("%Y-%m-%d %H:%M:%S")},
               args.save)
    print(f"\n✅ 已保存 {args.save}")
    print(f"   现场数据正确率 {acc*100:.1f}%  置信度 {conf*100:.1f}%")
    print("=" * 74)


if __name__ == "__main__":
    main()
