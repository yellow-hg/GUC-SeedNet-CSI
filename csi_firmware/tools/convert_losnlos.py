# -*- coding: utf-8 -*-
r"""
LOS/NLOS 数据集 → 我们的统一格式

源数据：Intel 5300 CSI Tool 的 .dat 文件
    · 30 子载波 × 3 天线 × 2 流
    · 采样率 320 Hz，每段 3 秒
    · 3 环境（E1/E2/E3）× 12 受试者 × 12 活动

转换：
    1. csiread.Intel 解析 + get_scaled_csi 校准
    2. 取天线 0 的幅度 → [n, 30]
    3. 从 320 Hz 重采样到 100 Hz
    4. 切 200 帧窗口（2 秒）
    5. 30 子载波 → 补齐到 64

活动映射（论文 Table 1）：
    A01 坐着不动    → sit
    A02 跌倒(坐姿)  → fall
    A03 躺下        → lie     ★ 新类
    A04 站着不动    → sit
    A05 跌倒(站姿)  → fall
    A06 走向RX      → walk
    A07 转身        → turn
    A08 走向TX      → walk
    A09 转身        → turn
    A10 站起        → sit
    A11 坐下        → sit
    A12 捡笔        → squat

用法: python convert_losnlos.py
输出: refs/losnlos_cache.npz
"""
import sys
import os
import glob
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import csiread

SRC = r"F:\newwork\refs\LOSNLOS_DAT"
OUT = r"F:\newwork\refs\losnlos_cache.npz"

SRC_HZ = 320.0
TGT_HZ = 100.0
WIN = 200
N_SUB_SRC = 30
N_SUB_TGT = 64

ACT_MAP = {
    1: "sit", 2: "fall", 3: "lie", 4: "sit", 5: "fall",
    6: "walk", 7: "turn", 8: "walk", 9: "turn",
    10: "sit", 11: "sit", 12: "squat",
}
ACT_NAMES = ["sit", "fall", "lie", "walk", "turn", "squat"]
ENV_NAMES = {"E1": "LOS", "E2": "LOS2", "E3": "NLOS"}


def parse_dat(path):
    """返回 [n, 30] 幅度矩阵，失败返回 None"""
    try:
        d = csiread.Intel(path, nrxnum=3, ntxnum=2, pl_size=0, if_report=False)
        d.read()
        if d.count < 50:
            return None
        sc = d.get_scaled_csi()            # [n, 30, Nrx, Ntx]
        amp = np.abs(sc[:, :, 0, 0]).astype(np.float32)   # 天线0, 流0
        return amp
    except Exception:
        return None


def resample_to(A, src_hz, tgt_hz, win, n_sub_tgt):
    """按时间重采样到 tgt_hz，切 win 帧窗口，子载波补齐"""
    n = A.shape[0]
    dur = n / src_hz
    n_out = int(dur * tgt_hz)
    if n_out < win:
        return None
    src_t = np.arange(n) / src_hz
    grid = np.linspace(src_t[0], src_t[-1], n_out)
    out = np.empty((n_out, A.shape[1]), dtype=np.float32)
    for k in range(A.shape[1]):
        out[:, k] = np.interp(grid, src_t, A[:, k])
    if A.shape[1] < n_sub_tgt:
        pad = np.zeros((n_out, n_sub_tgt - A.shape[1]), dtype=np.float32)
        out = np.concatenate([out, pad], axis=1)
    else:
        out = out[:, :n_sub_tgt]
    return out


def main():
    files = sorted(glob.glob(os.path.join(SRC, "*", "*.dat")))
    print(f"共 {len(files)} 个 .dat 文件")
    if not files:
        print("没有文件")
        return

    t0 = time.time()
    X, y_act, y_env, y_subj, y_trial = [], [], [], [], []
    env_list = sorted({os.path.basename(os.path.dirname(f)) for f in files})
    print(f"环境: {env_list}")
    print(f"活动映射: {ACT_MAP}")
    print()

    fail = 0
    for i, f in enumerate(files):
        base = os.path.basename(f).replace(".dat", "")
        parts = base.split("_")
        if len(parts) != 5:
            continue
        env, s, c, a, t = parts
        ai = int(a[1:])
        if ai not in ACT_MAP:
            continue
        amp = parse_dat(f)
        if amp is None:
            fail += 1
            continue
        rs = resample_to(amp, SRC_HZ, TGT_HZ, WIN, N_SUB_TGT)
        if rs is None:
            fail += 1
            continue
        # 每条记录切多个不重叠窗口
        n_win = rs.shape[0] // WIN
        for w in range(n_win):
            X.append(rs[w * WIN:(w + 1) * WIN])
            y_act.append(ACT_MAP[ai])
            y_env.append(env)
            y_subj.append(s)
            y_trial.append(f"{base}_w{w}")

        if (i + 1) % 40 == 0:
            print(f"  {i+1}/{len(files)}  已得 {len(X)} 窗口  "
                  f"{time.time()-t0:.0f}s")

    if not X:
        print("没有生成窗口")
        return

    X = np.stack(X).astype(np.float16)
    act_ids = np.array([ACT_NAMES.index(a) for a in y_act], dtype=np.int8)
    env_ids = np.array([env_list.index(e) for e in y_env], dtype=np.int8)
    subj_ids = np.array([int(s[1:]) for s in y_subj], dtype=np.int16)

    np.savez_compressed(OUT, X=X, act=act_ids, env=env_ids,
                        subj=subj_ids, trial=np.array(y_trial),
                        act_names=np.array(ACT_NAMES),
                        env_names=np.array([ENV_NAMES.get(e, e)
                                            for e in env_list]),
                        src_hz=SRC_HZ, tgt_hz=TGT_HZ)

    print()
    print("=" * 68)
    print(f"完成！{time.time()-t0:.0f}s  失败 {fail} 个文件")
    print(f"X 形状 {X.shape}  内存 {X.nbytes/1e6:.1f} MB")
    print(f"保存 → {OUT}  ({os.path.getsize(OUT)/1e6:.1f} MB)")
    print()
    print("活动分布：")
    for i, n in enumerate(ACT_NAMES):
        c = int((act_ids == i).sum())
        print(f"  {n:<8} {c:>5} 窗口")
    print()
    print("环境分布：")
    for i, e in enumerate(env_list):
        c = int((env_ids == i).sum())
        print(f"  {ENV_NAMES.get(e,e):<8} {c:>5} 窗口")
    print()
    print("受试者分布：")
    for s in sorted(set(subj_ids.tolist())):
        c = int((subj_ids == s).sum())
        print(f"  S{s:02d}  {c:>5} 窗口")
    print("=" * 68)


if __name__ == "__main__":
    main()
