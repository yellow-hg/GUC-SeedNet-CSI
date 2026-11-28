# -*- coding: utf-8 -*-
r"""
WiFall → 守望统一格式转换器（v2 简化版）

WiFall: ESP32-S3, 928 段, 10 人, fall/jump/sit/stand/walk, 每段约 3 秒
CSV: ESP32-CSI-Tool 格式（CSI_DATA 开头, 131 列）

输出: refs/wifall_cache.npz
"""
import sys
import os
import csv
import glob
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import warnings
warnings.filterwarnings("ignore")

import numpy as np
from unified_dataset import U2I, UNIFIED_CN

SRC = (r"F:\downloads\守望-WiFiCSI-项目包-完整版-v1.0"
       r"\守望-WiFiCSI-项目包-完整版-v1.0\守望-WiFiCSI-项目包"
       r"\07-公开数据集\WiFall")
MANIFEST = os.path.join(SRC, "manifest.csv")
OUT = r"F:\newwork\refs\wifall_cache.npz"

TGT_FPS = 100.0
WIN = 200
N_SUB = 64

LABEL_MAP = {"fall": "fall", "jump": "jump", "sit": "sit",
             "walk": "walk", "stand": "sit"}


def find_iq_col(row):
    best, best_n = -1, 0
    for j, v in enumerate(row):
        if v == "CSI_DATA":
            continue
        n = len(v.split())
        if n < 50:
            continue
        if n > best_n:
            best_n, best = n, j
    return best, best_n


def parse_amp(path, iq_col):
    """提取幅度矩阵 [帧数, 子载波]"""
    amps = []
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            if not line.startswith("CSI_DATA"):
                continue
            cols = line.split(",")
            if iq_col >= len(cols):
                continue
            try:
                iq = np.array([float(v) for v in cols[iq_col].split()],
                              dtype=np.float32)
            except Exception:
                continue
            if iq.size < 4:
                continue
            amps.append(np.sqrt(iq[0::2] ** 2 + iq[1::2] ** 2))
    if len(amps) < 40:
        return None
    return np.stack(amps)


def to_windows(A, src_fps, n_sub=64):
    """重采样到 100Hz，切 200 帧窗口，补齐子载波"""
    n = A.shape[0]
    n_tgt = int(round(n * TGT_FPS / src_fps))
    if n_tgt < WIN:
        return []
    grid = np.linspace(0, n - 1, n_tgt)
    Rs = np.empty((n_tgt, min(A.shape[1], n_sub)), dtype=np.float32)
    for k in range(Rs.shape[1]):
        Rs[:, k] = np.interp(grid, np.arange(n), A[:, k])
    if Rs.shape[1] < n_sub:
        pad = np.zeros((n_tgt, n_sub - Rs.shape[1]), np.float32)
        Rs = np.concatenate([Rs, pad], axis=1)
    wins = []
    for i in range(0, n_tgt - WIN + 1, WIN):
        wins.append(Rs[i:i + WIN])
    return wins


def main():
    t0 = time.time()

    with open(MANIFEST, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    print(f"manifest: {len(rows)} 段")
    by_file = {os.path.basename(r["file"]): r for r in rows}

    # 探测 I/Q 列
    probe = sorted(glob.glob(os.path.join(SRC, "raw", "**", "*.csv"), recursive=True))[0]
    iq_col = None
    with open(probe, encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("CSI_DATA"):
                iq_col, n = find_iq_col(line.split(","))
                print(f"I/Q 列 = {iq_col}（{n} 个值）")
                break

    # 估算实际帧率（用第一个文件的行数和时长）
    sample_info = next(iter(by_file.values()))
    print(f"样例时长 {sample_float(info['duration_s']):.2f} 秒")

    X, y_act, y_sub, y_split, y_lbl = [], [], [], [], []
    done = fail = 0

    all_csv = sorted(glob.glob(os.path.join(SRC, "raw", "**", "*.csv"),
                               recursive=True))
    print(f"共 {len(all_csv)} 个 CSV")

    for path in all_csv:
        name = os.path.basename(path)
        info = by_file.get(name)
        if info is None:
            continue
        uni = LABEL_MAP.get(info["action"])
        if uni is None:
            continue
        amp = parse_amp(path, iq_col)
        if amp is None:
            fail += 1
            continue
        # 实际帧率 = 帧数 / 时长
        fps = amp.shape[0] / max(0.5, float(info["duration_s"]))
        if fps < 30:
            fail += 1
            continue
        wins = to_windows(amp, fps)
        for w in wins:
            X.append(w)
            y_act.append(uni)
            y_sub.append(info["subject"])
            y_split.append(info["split"])
            y_lbl.append(info["action"])
        done += 1
        if done % 150 == 0:
            print(f"  {done} 文件 → {len(X)} 窗口  {time.time()-t0:.0f}s")

    if not X:
        print("没有生成窗口")
        return

    X = np.stack(X).astype(np.float16)
    act_ids = np.array([U2I[v] for v in y_act], np.int64)
    subj = np.array([int(s[2:]) for s in y_sub], np.int16)
    splits = np.array(y_split)

    np.savez_compressed(OUT, X=X, act=act_ids, subj=subj, split=splits,
                        label=np.array(y_lbl),
                        uni=np.array(y_act))
    print()
    print("=" * 68)
    print(f"完成！{done} 文件 → {len(X)} 窗口  {time.time()-t0:.0f}s  失败 {fail}")
    print(f"X {X.shape}  保存 {OUT}  {os.path.getsize(OUT)/1e6:.1f} MB")
    print()
    print("动作分布：")
    cc = {}
    for k, u in LABEL_MAP.items():
        n = y_act.count(u)
        cc[k] = n
    for a in set(y_lbl):
        print(f"  {a:<8} {y_lbl.count(a):>5} → {UNIFIED_CN[U2I[LABEL_MAP[a]]]}")
    print()
    print("统一类分布：")
    for u in sorted(set(y_act)):
        print(f"  {u:<6} {y_act.count(u):>5}")
    print()
    print("受试者：", sorted(set(y_sub)))
    print("划分：", {s: y_split.count(s) for s in set(y_split)})
    print("=" * 68)


if __name__ == "__main__":
    main()
