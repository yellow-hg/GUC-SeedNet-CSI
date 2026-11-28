# -*- coding: utf-8 -*-
r"""
实时验证 —— 用校准后的模型测试空房间识别

用法: python verify_live.py --seconds 30 --thr 0.50
"""
import sys
import time
import argparse
from collections import Counter

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import serial

from csi_io import parse_csi_line
from unified_dataset import csibench_norm, UNIFIED_CN, N_SUB, WIN
from cnn_model import CSICNN


def load_model(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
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
    return net, float(ck.get("temperature", 0.65))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM12")
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--thr", type=float, default=0.50)
    ap.add_argument("--model", default="raw/cnn_v3_cal.pth")
    args = ap.parse_args()

    torch.set_num_threads(14)
    net, T = load_model(args.model)
    print(f"模型 {args.model}   T={T:.2f}   阈值 {args.thr}")

    ser = serial.Serial(args.port, 921600, timeout=0.2)
    ser.setRTS(False)
    ser.setDTR(False)
    buf, rssi = [], []
    t0 = time.time()
    print(f"采 {args.seconds} 秒…")
    while time.time() - t0 < args.seconds:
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
        rssi.append(r)
    ser.close()

    A = np.stack(buf)[::2]
    fps = len(buf) / args.seconds
    print(f"  {len(buf)} 帧 = {fps:.0f} Hz   "
          f"RSSI {np.mean(rssi):.0f} dBm   幅度均值 {A.mean():.2f}")
    print()

    rows = []
    for i in range(0, len(A) - WIN + 1, WIN):
        seg = A[i:i + WIN, :N_SUB]
        x = csibench_norm(seg.astype(np.float32))
        t = torch.from_numpy(x).unsqueeze(0).unsqueeze(0).permute(0, 1, 3, 2)
        with torch.no_grad():
            p = torch.softmax(net(t)["act"] / T, 1)[0].numpy()
        k = int(p.argmax())
        c = float(p[k])
        disp = UNIFIED_CN[k] if c >= args.thr else "不确定"
        rows.append((disp, UNIFIED_CN[k], c))

    print("逐窗口结果：")
    print("  {:^6}{:^10}{:^10}{:>10}".format("窗口", "显示", "判定", "置信度"))
    print("  " + "-" * 36)
    for i, (d, k, c) in enumerate(rows, 1):
        print("  {:<6}{:<10}{:<10}{:>9.1f}%".format(i, d, k, c * 100))

    cnt = Counter(d for d, _, _ in rows)
    n_wuren = sum(1 for d, _, _ in rows if d == "无人")
    n_unc = cnt.get("不确定", 0)
    print()
    print("  显示分布: {}".format(dict(cnt)))
    print("  判为「无人」: {}/{} = {:.0f}%".format(
        n_wuren, len(rows), n_wuren / len(rows) * 100))
    print("  拒识次数: {} ({:.0f}%)".format(
        n_unc, n_unc / len(rows) * 100))
    print("  平均置信度: {:.1f}%".format(
        np.mean([c for _, _, c in rows]) * 100))
    print()
    if n_wuren / len(rows) >= 0.8:
        print("  ✅ 空房间识别正常")
    elif n_wuren / len(rows) >= 0.5:
        print("  ⚠ 空房间识别过半，但有波动")
    else:
        print("  ❌ 空房间识别失败，需要重新校准")


if __name__ == "__main__":
    main()
