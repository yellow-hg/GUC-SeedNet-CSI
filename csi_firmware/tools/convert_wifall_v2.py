# -*- coding: utf-8 -*-
"""WiFall → 守望格式（csv.reader 正确处理引号版）"""
import sys, os, csv, glob, time
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from unified_dataset import U2I

SRC = (r"F:\downloads\守望-WiFiCSI-项目包-完整版-v1.0"
       r"\守望-WiFiCSI-项目包-完整版-v1.0\守望-WiFiCSI-项目包"
       r"\07-公开数据集\WiFall")
OUT = r"F:\newwork\refs\wifall_cache.npz"
WIN, TGT_HZ, N_SUB = 200, 100.0, 64
LM = {"fall":"fall","jump":"jump","sit":"sit","walk":"walk","stand":"sit"}

# ---- 探测 I/Q 列 ----
probe = sorted(glob.glob(os.path.join(SRC, "raw", "**", "*.csv"), recursive=True))[0]
print("探测:", os.path.basename(probe))
with open(probe, encoding="utf-8", errors="ignore") as f:
    reader = csv.reader(f)
    for row in reader:
        if row and row[0] == "CSI_DATA":
            # 找最大 token 数的列
            best, bn = -1, 0
            for j, v in enumerate(row):
                n = len(v.split())
                if n > bn: bn, best = n, j
            print(f"  最大 token 列: {best} ({bn} 个)")
            # 也试: 从列 12 开始每列一个值
            n_tail = len(row) - 12
            print(f"  列 12 起有 {n_tail} 列")
            break

# 确认: CSI_DATA 行的数据在哪个列
with open(probe, encoding="utf-8", errors="ignore") as f:
    reader = csv.reader(f)
    for row in reader:
        if row and row[0] == "CSI_DATA":
            # 打印列 11, 12, 130 的内容
            for j in [11, 12, 129, 130]:
                v = row[j] if j < len(row) else "N/A"
                if len(v) > 60: v = v[:60] + "..."
                print(f"  列{j}: '{v}'")
            break

# ---- 判断 I/Q 提取方式 ----
with open(probe, encoding="utf-8", errors="ignore") as f:
    reader = csv.reader(f)
    for row in reader:
        if row and row[0] == "CSI_DATA":
            # 方法1: 最后 1 列（空格分隔）
            last_tokens = len(row[-1].split())
            # 方法2: 列 12 起每列 1 值
            n_tail = len(row) - 12
            if last_tokens >= 50:
                IQ_MODE = "last_col"
                print(f"\n✅ I/Q 在最后 1 列 ({last_tokens} 个值)")
            elif n_tail >= 100:
                IQ_MODE = "cols_12plus"
                print(f"\n✅ I/Q 从列 12 起 ({n_tail} 列)")
            else:
                print("\n❌ 无法确定 I/Q 位置")
                sys.exit(1)
            break

def parse_amp(path):
    amps = []
    with open(path, encoding="utf-8", errors="ignore") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row or row[0] != "CSI_DATA": continue
            try:
                if IQ_MODE == "last_col":
                    iq = np.array([float(v.strip(chr(91)+chr(93)+chr(44)+chr(34)+chr(32))) for v in row[-1].split()],
                                  dtype=np.float32)
                else:
                    iq = np.array([float(v) for v in row[12:]],
                                  dtype=np.float32)
                if iq.size < 4: continue
                amps.append(np.sqrt(iq[0::2]**2 + iq[1::2]**2))
            except (ValueError, IndexError):
                continue
    return np.stack(amps) if len(amps) >= 40 else None

def to_windows(A, fps):
    n = A.shape[0]
    n_tgt = int(n * TGT_HZ / fps)
    if n_tgt < WIN: return []
    grid = np.linspace(0, n-1, n_tgt)
    nc = min(A.shape[1], N_SUB)
    Rs = np.empty((n_tgt, nc), dtype=np.float32)
    for k in range(nc):
        Rs[:, k] = np.interp(grid, np.arange(n), A[:, k])
    if nc < N_SUB:
        Rs = np.concatenate([Rs, np.zeros((n_tgt, N_SUB-nc), np.float32)], axis=1)
    return [Rs[i:i+WIN] for i in range(0, n_tgt-WIN+1, WIN)]

# ---- 主转换 ----
print("\n全量转换…")
with open(os.path.join(SRC, "manifest.csv"), encoding="utf-8-sig") as f:
    manifest = {os.path.basename(r["file"]): r
                for r in csv.DictReader(f)}

all_csv = sorted(glob.glob(os.path.join(SRC, "raw", "**", "*.csv"),
                           recursive=True))
print(f"共 {len(all_csv)} CSV")

X, y_act, y_sub, y_split, y_lbl = [], [], [], [], []
done = fail = 0
t0 = time.time()

for path in all_csv:
    name = os.path.basename(path)
    info = manifest.get(name)
    if info is None: continue
    uni = LM.get(info["action"])
    if uni is None: continue
    A = parse_amp(path)
    if A is None: fail += 1; continue
    fps = A.shape[0] / max(0.5, float(info["duration_s"]))
    if fps < 20: fail += 1; continue
    wins = to_windows(A, fps)
    for w in wins:
        X.append(w); y_act.append(uni)
        y_sub.append(info["subject"])
        y_split.append(info["split"]); y_lbl.append(info["action"])
    done += 1
    if done % 100 == 0:
        print(f"  {done} 文件 → {len(X)} 窗  {time.time()-t0:.0f}s")

if not X:
    print("❌ 无窗口"); sys.exit(1)

X = np.stack(X).astype(np.float16)
act_ids = np.array([U2I[v] for v in y_act], np.int64)
subj = np.array([int(s[2:]) for s in y_sub], np.int16)

np.savez_compressed(OUT, X=X, act=act_ids, subj=subj,
                    split=np.array(y_split), label=np.array(y_lbl))
print(f"\n{'='*66}")
print(f"完成! {done} 文件 → {len(X)} 窗  失败 {fail}  {time.time()-t0:.0f}s")
print(f"X {X.shape}  {os.path.getsize(OUT)/1e6:.1f} MB")
for a in sorted(set(y_act)):
    print(f"  {a:<8}{y_act.count(a):>5} → {UNIFIED_CN[U2I[LM[a]]]}")
for s in sorted(set(y_split)):
    print(f"  {s:<12}{y_split.count(s):>4}")
print(f"{'='*66}")
