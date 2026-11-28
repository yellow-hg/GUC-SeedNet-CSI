# -*- coding: utf-8 -*-
r"""
现场校准 —— 用当前位置的数据微调模型

流程：
  1. 采集当前位置的「空房间」数据（房间现在没人，最佳时机）
  2. 构造窗口，标为 empty
  3. 混合回放数据微调 CNN
  4. 验证：空房间现在应该判为「无人」

用法:
    python calibrate_now.py --seconds 90
    python calibrate_now.py --seconds 90 --also-someone   # 如果有人在
"""
import sys
import os
import time
import argparse

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import serial
from torch.utils.data import DataLoader

from csi_io import parse_csi_line
from unified_dataset import (load_all, csibench_norm, UNIFIED_CN,
                             N_CLASS, WIN, N_SUB)
from cnn_model import CSICNN

WIN_HOP = 100          # 窗口步长


def capture(port, baud, seconds):
    print(f"  采集 {seconds} 秒（保持无人）…", end="", flush=True)
    buf = []
    try:
        ser = serial.Serial(port, baud, timeout=0.2)
        ser.setRTS(False); ser.setDTR(False)
    except Exception as e:
        print(f"\n  串口打不开: {e}")
        return None
    t0 = time.time()
    while time.time() - t0 < seconds:
        line = ser.readline().decode("utf-8", errors="ignore").strip()
        if not line:
            continue
        p = parse_csi_line(line)
        if p is None:
            continue
        r, iq = p
        if iq.size < N_SUB * 2:
            continue
        a = iq.astype(np.float32).reshape(-1, 2)
        buf.append(np.sqrt(a[:, 0] ** 2 + a[:, 1] ** 2))
    try:
        ser.close()
    except Exception:
        pass
    print(f" 完成（{len(buf)} 帧，{len(buf)/seconds:.0f} Hz）")
    return np.stack(buf) if buf else None


def build_windows(A, hop=WIN_HOP):
    """把长序列切成 WIN 帧的窗口（已在 200Hz，隔帧取一 → 100Hz）"""
    A = A[::2]                       # 200Hz → 100Hz
    wins = []
    i = 0
    while i + WIN <= len(A):
        wins.append(A[i:i + WIN, :N_SUB])
        i += hop
    return np.stack(wins) if wins else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM12")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--seconds", type=float, default=90)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--replay", type=float, default=2.0)
    ap.add_argument("--base", default="raw/cnn_v3.pth")
    ap.add_argument("--save", default="raw/cnn_v3_cal.pth")
    args = ap.parse_args()

    torch.set_num_threads(14)
    dev = "cpu"

    print("=" * 78)
    print("现场校准：用当前位置的空房间数据微调")
    print("=" * 78)

    # ---------- 1. 采集 ----------
    print("\n[1] 采集当前位置空房间数据")
    A_live = capture(args.port, args.baud, args.seconds)
    if A_live is None:
        return
    W_live = build_windows(A_live)
    if W_live is None:
        print("  窗口数量不足")
        return
    print(f"  得到 {len(W_live)} 个窗口  形状 {W_live.shape}")

    # 实时数据统计
    x = csibench_norm(W_live[0].astype(np.float32))
    d = np.abs(np.diff(x, axis=0)).mean()
    print(f"  帧间 MAD = {d:.5f}（P1 空房间约 0.00112）")

    # ---------- 2. 加载旧模型 ----------
    print("\n[2] 加载已训练的 CNN")
    ck = torch.load(args.base, map_location=dev, weights_only=False)
    net = CSICNN(n_sub=N_SUB, window=WIN, n_class=N_CLASS).to(dev)
    net.load_state_dict(ck["state"])
    T_old = float(ck.get("temperature", 1.0))
    print(f"  已加载 cnn_v1.pth（T={T_old:.2f}）")

    def predict(A_arr, net, T):
        x = csibench_norm(A_arr.astype(np.float32))
        t = torch.from_numpy(x).unsqueeze(0).unsqueeze(0).permute(0, 1, 3, 2)
        with torch.no_grad():
            lo = net(t)["act"] / T
            prob = torch.softmax(lo, 1)[0].numpy()
        i = int(prob.argmax())
        return UNIFIED_CN[i], float(prob[i])

    # 校准前
    print("\n[3] 校准前：实时数据的预测")
    before = []
    for w in W_live[:10]:
        c, p = predict(w, net, T_old)
        before.append((c, p))
    from collections import Counter
    cnt = Counter(c for c, _ in before)
    print(f"  预测分布: {dict(cnt)}")
    print(f"  平均置信度: {np.mean([p for _, p in before])*100:.1f}%")
    print(f"  → 判为「无人」的比例: "
          f"{sum(1 for c,_ in before if c=='无人')/len(before)*100:.0f}%")

    # ---------- 3. 微调 ----------
    print("\n[4] 微调：混合实时数据 + 回放数据")
    X, y, d_ = load_all(verbose=False)
    n_rep = min(len(y), int(len(W_live) * args.replay) + 4000)
    rng = np.random.default_rng(0)
    ridx = rng.choice(len(y), size=n_rep, replace=False)

    X_tr = np.concatenate([W_live, X[ridx]])
    y_tr = np.concatenate([np.zeros(len(W_live), dtype=y.dtype), y[ridx]])
    print(f"  训练集: 实时空房间 {len(W_live)} + 回放 {n_rep} = {len(y_tr)}")
    print(f"  类别分布: 无人 {int((y_tr==0).sum())} / 其他 {int((y_tr!=0).sum())}")

    class DS(torch.utils.data.Dataset):
        def __init__(self, X, y):
            self.X, self.y = X, y

        def __len__(self):
            return len(self.y)

        def __getitem__(self, i):
            x = csibench_norm(self.X[i].astype(np.float32))
            t = torch.from_numpy(x).unsqueeze(0).permute(0, 2, 1)
            return t, int(self.y[i])

    ds = DS(X_tr, y_tr)
    dl = DataLoader(ds, batch_size=48, shuffle=True, num_workers=0,
                    drop_last=True)
    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-4, weight_decay=2e-2)
    ce = nn.CrossEntropyLoss(label_smoothing=0.05)

    for ep in range(args.epochs):
        net.train()
        tot, n = 0.0, 0
        t0 = time.time()
        for x, a in dl:
            x, a = x.to(dev), a.to(dev)
            out = net(x)
            loss = ce(out["act"], a)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            tot += loss.item() * x.size(0)
            n += x.size(0)
        print(f"  ep{ep+1}/{args.epochs} loss={tot/max(n,1):.4f} "
              f"({time.time()-t0:.0f}s)")

    # ---------- 4. 验证 ----------
    print("\n[5] 校准后：同样的实时数据")
    net.eval()
    T_new = 0.70
    after = []
    for w in W_live[:20]:
        c, p = predict(w, net, T_new)
        after.append((c, p))
    cnt2 = Counter(c for c, _ in after)
    print(f"  预测分布: {dict(cnt2)}")
    print(f"  平均置信度: {np.mean([p for _, p in after])*100:.1f}%")
    print(f"  → 判为「无人」的比例: "
          f"{sum(1 for c,_ in after if c=='无人')/len(after)*100:.0f}%")

    # 回归检查：不能把别的类搞坏
    print("\n[6] 回归检查（P1 各类是否还认得）")
    import glob
    from csi_io import load_csi_csv
    from unified_dataset import U2I
    print(f"  {'类别':<8}{'校准前':>10}{'校准后':>10}")
    print("  " + "-" * 30)
    for tag in ["empty", "walk", "fall", "squat"]:
        fs = sorted(glob.glob(f"raw/p1_{tag}_*.csv"))[:20]
        if not fs:
            continue
        b_ok = a_ok = 0
        for f in fs:
            _, _, amp, _ = load_csi_csv(f)
            if len(amp) < WIN * 2:
                continue
            seg = amp[::2][:WIN, :N_SUB]
            cb, _ = predict(seg, net, T_old)
            ca, _ = predict(seg, net, T_new)
            if cb == UNIFIED_CN[U2I[tag]]:
                b_ok += 1
            if ca == UNIFIED_CN[U2I[tag]]:
                a_ok += 1
        print(f"  {tag:<8}{b_ok:>4}/{len(fs):<5}{a_ok:>4}/{len(fs):<5}")

    # ---------- 5. 保存 ----------
    torch.save({"state": net.state_dict(), "temperature": T_new,
                "win": WIN, "n_sub": N_SUB, "arch": "cnn",
                "calibrated_at": time.strftime("%Y-%m-%d %H:%M:%S")},
               args.save)
    print(f"\n✅ 已保存 {args.save}")
    print(f"  用法: python live_test.py --port COM12 --reject 0.55")
    print(f"  （需要把存档里 cnn_v1.pth 换成 {os.path.basename(args.save)}）")
    print("=" * 78)


if __name__ == "__main__":
    main()
