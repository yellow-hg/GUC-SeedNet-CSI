# -*- coding: utf-8 -*-
r"""
把 ESP-Fi HAR 的 2240 个原始 CSV 转成 numpy 缓存
输出: F:\newwork\refs\espfi_cache.npz

CSV 列（30 列）里我们只需要 data 列（104 个 int8 = 52 组 imag/real）。
文件名 X-Y-Z-M: X=环境(1-4) Y=受试者(1-8) Z=动作(1-7) M=试次(1-10)
动作映射（从 .mat 目录核对得出，README 里写的是错的）:
    1=run 2=walk 3=jump 4=squat 5=arm_wave 6=turn 7=fall
"""
import csv
import glob
import os
import re
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np

ROOT = r"F:\newwork\refs\ESP-Fi_dataset"
OUT = r"F:\newwork\refs\espfi_cache.npz"

ACT = {1: "run", 2: "walk", 3: "jump", 4: "squat",
       5: "arm_wave", 6: "turn", 7: "fall"}

FIXED_T = 950   # 与官方 .mat 一致，超过截断，不足补零


def parse_data_field(s):
    s = s.strip()
    if s.startswith("["):
        s = s[1:]
    if s.endswith("]"):
        s = s[:-1]
    vals = np.fromstring(s, sep=",", dtype=np.int16)
    return vals


def main():
    files = sorted(glob.glob(os.path.join(ROOT, "*", "csv", "*.csv")))
    print(f"找到 {len(files)} 个 CSV")

    if not files:
        print("错误：没找到文件，检查路径")
        return

    X = np.zeros((len(files), FIXED_T, 52), dtype=np.float32)
    meta = np.zeros((len(files), 4), dtype=np.int16)   # env, subj, act, trial
    ok = 0
    t0 = time.time()

    for i, fp in enumerate(files):
        name = os.path.basename(fp).replace(".csv", "")
        m = re.match(r"(\d+)-(\d+)-(\d+)-(\d+)", name)
        if not m:
            continue
        env, subj, act, trial = [int(g) for g in m.groups()]
        meta[i] = [env, subj, act, trial]

        frames = []
        try:
            with open(fp, encoding="utf-8", errors="ignore") as fh:
                r = csv.DictReader(fh)
                for row in r:
                    if row.get("type") != "CSI_DATA":
                        continue
                    try:
                        vals = parse_data_field(row["data"])
                    except Exception:
                        continue
                    if vals.size < 104:
                        continue
                    v = vals[:104].astype(np.float32).reshape(52, 2)
                    amp = np.sqrt(v[:, 0] ** 2 + v[:, 1] ** 2)
                    frames.append(amp)
                    if len(frames) >= FIXED_T:
                        break
        except Exception as e:
            print(f"  跳过 {name}: {e}")
            continue

        if len(frames) == 0:
            continue
        arr = np.array(frames, dtype=np.float32)
        n = min(len(arr), FIXED_T)
        X[i, :n] = arr[:n]
        if n < FIXED_T:                     # 短了就用最后帧填满
            X[i, n:] = arr[-1]
        ok += 1

        if (i + 1) % 200 == 0:
            el = time.time() - t0
            print(f"  {i+1}/{len(files)}  已用 {el:.0f}s  "
                  f"预计还需 {el/(i+1)*(len(files)-i-1):.0f}s")

    print(f"\n成功解析 {ok}/{len(files)}")
    meta = meta[:ok]
    X = X[:ok]

    np.savez_compressed(OUT, X=X, meta=meta)
    sz = os.path.getsize(OUT) / 1024 / 1024
    print(f"已保存: {OUT}  ({sz:.0f} MB)")

    # 统计
    envs, subjs, acts = meta[:, 0], meta[:, 1], meta[:, 2]
    print("\n=== 数据分布 ===")
    print(f"  环境: {sorted(set(envs.tolist()))}")
    print(f"  受试者: {sorted(set(subjs.tolist()))}")
    print(f"  动作: {sorted(set(acts.tolist()))}")
    for a in sorted(set(acts.tolist())):
        print(f"    {a}={ACT.get(int(a),'?'):<9} {(acts==a).sum():>4} 个")
    print(f"\n  每个环境: ", end="")
    for e in sorted(set(envs.tolist())):
        print(f"{e}:{(envs==e).sum()}  ", end="")
    print()
    print(f"  每个受试者: ", end="")
    for s in sorted(set(subjs.tolist())):
        print(f"{s}:{(subjs==s).sum()}  ", end="")
    print()


if __name__ == "__main__":
    main()
