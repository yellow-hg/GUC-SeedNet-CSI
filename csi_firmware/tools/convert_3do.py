# -*- coding: utf-8 -*-
r"""
3DO 数据集转换 —— 把 TU Wien 的 3DO 转成我们可用的格式

3DO 结构:
    extracted/3DO/d{1,2,3}/{b*,l*,s*}/
        csiposreg.csv          —— ESP32-CSI-Tool 原始格式（含 x,y,z 坐标）
        csiposreg_complex.npy  —— 预处理好的复数 CSI [N, 52]

    目录含义（TU Wien 在奥地利，用德语缩写）:
        b* = Bewegung（运动/行走）
        l* = liegen（躺下，论文里说"模拟跌倒场景"）
        s* = sitzen（坐着）
    d1/d2/d3 = 第 1/2/3 天（第 3 天挪了家具）

输出:
    refs/3do_cache.npz  —— 幅度矩阵 + 标签
    {"amp": [N, T, 52], "act": [N], "day": [N], "pos": [N], "act_names": [...]}
"""
import sys
import os
import glob

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import warnings
warnings.filterwarnings("ignore")

import numpy as np

ROOT = r"F:\newwork\refs\3DO\extracted\3DO"
OUT = r"F:\newwork\refs\3do_cache.npz"

ACT_MAP = {
    "b": ("walk", "行走/运动"),
    "l": ("lie", "躺下(跌倒模拟)"),
    "s": ("sit", "坐着"),
}
DAY_LIST = ["d1", "d2", "d3"]
WIN = 400          # 与我们的模型窗口一致
STRIDE = 400


def main():
    print("=" * 70)
    print("3DO 数据集转换")
    print("=" * 70)
    print(f"源目录: {ROOT}")

    if not os.path.isdir(ROOT):
        print(f"  目录不存在，请先解压 3DO.zip")
        return

    amps, acts, days, poss = [], [], [], []
    stats = {}

    for day in DAY_LIST:
        dd = os.path.join(ROOT, day)
        if not os.path.isdir(dd):
            continue
        for sub in sorted(os.listdir(dd)):
            sd = os.path.join(dd, sub)
            if not os.path.isdir(sd):
                continue
            prefix = sub[0].lower()
            if prefix not in ACT_MAP:
                continue
            tag, cn = ACT_MAP[prefix]

            npy = os.path.join(sd, "csiposreg_complex.npy")
            if not os.path.exists(npy):
                continue
            try:
                z = np.load(npy, mmap_mode="r")
            except Exception as e:
                print(f"  跳过 {day}/{sub}: {e}")
                continue

            amp = np.abs(np.asarray(z, dtype=np.complex64)).astype(np.float32)
            n = len(amp)
            if n < WIN:
                continue

            nwin = 0
            for st in range(0, n - WIN + 1, STRIDE):
                amps.append(amp[st:st + WIN])
                acts.append(list(ACT_MAP).index(prefix))
                days.append(DAY_LIST.index(day))
                poss.append(0)          # 3DO 位置统一记 0
                nwin += 1
            stats[f"{day}/{sub}"] = (tag, n, nwin)
            print(f"  {day}/{sub:<6} {cn:<14} {n:>7} 帧 → {nwin:>3} 窗口")

    if not amps:
        print("\n没有可用数据")
        return

    amp_arr = np.stack(amps).astype(np.float32)
    act_arr = np.array(acts, dtype=np.int64)
    day_arr = np.array(days, dtype=np.int64)
    pos_arr = np.array(poss, dtype=np.int64)

    print()
    print("=" * 70)
    print("统计")
    print("=" * 70)
    print(f"  窗口总数 : {len(amp_arr)}")
    print(f"  阵列形状 : {amp_arr.shape}")
    print(f"  幅度范围 : {amp_arr.min():.2f} ~ {amp_arr.max():.2f}")
    print()
    print(f"  {'类别':<16}{'总窗口':>8}{'Day1':>8}{'Day2':>8}{'Day3':>8}")
    print("  " + "-" * 50)
    for i, (k, (tag, cn)) in enumerate(ACT_MAP.items()):
        m = act_arr == i
        print(f"  {cn:<16}{m.sum():>8}"
              f"{(m & (day_arr==0)).sum():>8}"
              f"{(m & (day_arr==1)).sum():>8}"
              f"{(m & (day_arr==2)).sum():>8}")

    np.savez_compressed(
        OUT,
        amp=amp_arr, act=act_arr, day=day_arr, pos=pos_arr,
        act_names=np.array([v[1] for v in ACT_MAP.values()]),
        day_names=np.array(DAY_LIST))
    mb = os.path.getsize(OUT) / 1e6
    print()
    print(f"  ✅ 已保存 {OUT}  ({mb:.1f} MB)")
    print("=" * 70)


if __name__ == "__main__":
    main()
