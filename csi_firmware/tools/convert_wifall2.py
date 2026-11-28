# -*- coding: utf-8 -*-
"""WiFall → 守望格式（自诊断一体化版）"""
import sys, os, csv, glob, time
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from unified_dataset import U2I

SRC = (r"F:\downloads\守望-WiFiCSI-项目包-完整版-v1.0"
       r"\守望-WiFiCSI-项目包-完整版-v1.0\守望-WiFiCSI-项目包"
       r"\07-公开数据集\WiFall")
OUT = r"F:\newwork\refs\wifall_cache.npz"
WIN, TGT, N_SUB = 200, 100.0, 64
LM = {"fall":"fall","jump":"jump","sit":"sit","walk":"walk","stand":"sit"}

# ---- 第一步：读一个文件，诊断列结构 ----
probe = sorted(glob.glob(os.path.join(SRC, "raw", "**", "*.csv"), recursive=True))[0]
print("诊断文件:", os.path.basename(probe))
with open(probe, encoding="utf-8", errors="ignore") as f:
    for line in f:
        if not line.startswith("CSI_DATA"): continue
        cols = line.rstrip("\n").split(",")
        print(f"列数: {len(cols)}")
        # 找含最多空格分隔 token 的列
        for j, v in enumerate(cols):
            n = len(v.split())
            if n >= 20:
                print(f"  列{j}: {n} 个 token, 前3个: {v.split()[:3]}")
        # 也打印列 12~20 的原始内容
        print("  列 12-20 原始值:")
        for j in range(12, min(21, len(cols))):
            v = cols[j]
            print(f"    [{j}] = '{v[:60]}'")
        break

# ---- 第二步：确定解析方法 ----
with open(probe, encoding="utf-8", errors="ignore") as f:
    for line in f:
        if not line.startswith("CSI_DATA"): continue
        cols = line.rstrip("\n").split(",")
        # 方法: CSI 数据可能在最后 1 列（空格分隔）或分布在多列
        # 试: 最后 1 列
        last = cols[-1]
        nt = len(last.split())
        if nt >= 50:
            IQ_COL = len(cols) - 1
            IQ_IN_ONE = True
            print(f"\n✅ I/Q 数据在最后一列(列{IQ_COL})，{nt} 个值")
        else:
            # 试: 从列 12 开始每列 1 个值
            nvals = len(cols) - 12
            if nvals >= 50:
                IQ_COL = 12
                IQ_IN_ONE = False
                print(f"\n✅ I/Q 数据从列12开始，{nvals} 列各1个值")
            else:
                print("\n❌ 无法定位 I/Q 数据")
                sys.exit(1)
        break

# ---- 第三步：完整转换 ----
print("\n开始全量转换…")
with open(os.path.join(SRC, "manifest.csv"), encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))
by_file = {os.path.basename(r["file"]): r for r in rows}

all_csv = sorted(glob.glob(os.path.join(SRC, "raw", "**", "*.csv"), recursive=True))
print(f"共 {len(all_csv)} 个 CSV")

X, y_act, y_sub, y_split = [], [], [], []
done = fail = 0
t0 = time.time()

for path in all_csv:
    name = os.path.basename(path)
    info = by_file.get(name)
    if info is None: continue
    uni = LM.get(info["action"])
    if uni is None: continue

    amps = []
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            if not line.startswith("CSI_DATA"): continue
            cols = line.rstrip("\n").split(",")
            try:
                if IQ_IN_ONE:
                    iq = np.array([float(v) for v in cols[IQ_COL].split()],
                                  dtype=np.float32)
                else:
                    iq = np.array([float(v) for v in cols[IQ_COL:]],
                                  dtype=np.float32)
                if iq.size < 4: continue
                amps.append(np.sqrt(iq[0::2]**2 + iq[1::2]**2))
            except Exception:
                continue

    if len(amps) < 40:
        fail += 1; continue
    A = np.stack(amps)
    fps = A.shape[0] / max(0.5, float(info["duration_s"]))
    if fps < 20: fail += 1; continue

    # 重采样到 100 Hz
    n_tgt = int(A.shape[0] * TGT / fps)
    if n_tgt < WIN:
        fail += 1; continue
    grid = np.linspace(0, A.shape[0]-1, n_tgt)
    Rs = np.empty((n_tgt, min(A.shape[1], N_SUB)), dtype=np.float32)
    for k in range(Rs.shape[1]):
        Rs[:, k] = np.interp(grid, np.arange(A.shape[0]), A[:, k])
    if Rs.shape[1] < N_SUB:
        Rs = np.concatenate([Rs, np.zeros((n_tgt, N_SUB-Rs.shape[1]), np.float32)], axis=1)
    else:
        Rs = Rs[:, :N_SUB]

    for i in range(0, n_tgt - WIN + 1, WIN):
        X.append(Rs[i:i+WIN])
        y_act.append(uni)
        y_sub.append(info["subject"])
        y_split.append(info["split"])
    done += 1
    if done % 150 == 0:
        print(f"  {done} 文件 → {len(X)} 窗口  {time.time()-t0:.0f}s")

if not X:
    print("没有窗口"); sys.exit(1)

X = np.stack(X).astype(np.float16)
act_ids = np.array([U2I[v] for v in y_act], np.int64)
subj = np.array([int(s[2:]) for s in y_sub], np.int16)
np.savez_compressed(OUT, X=X, act=act_ids, subj=subj, split=np.array(y_split),
                    label=np.array(y_lbl := y_act))

print()
print("="*66)
print(f"完成! {done} 文件 → {len(X)} 窗口  失败 {fail}  {time.time()-t0:.0f}s")
print(f"X {X.shape}  {os.path.getsize(OUT)/1e6:.1f} MB")
for a in sorted(set(y_act)):
    print(f"  {a:<8}{y_act.count(a):>5} → {UNIFIED_CN[U2I[LM[a]]]}")
for s in sorted(set(y_split)):
    print(f"  {s:<12}{y_split.count(s):>4}")
print(f"  受试者: {sorted(set(y_sub))}")
print("="*66)
