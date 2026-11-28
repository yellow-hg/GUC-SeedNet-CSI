# -*- coding: utf-8 -*-
r"""
统一数据集 —— 把三个数据集合成一套训练管线

数据源:
    1. 我们的      : P1 270 + P2 270 段，8 类，64 子载波
    2. 3DO         : 3733 窗口，3 类，52 子载波（ESP32-S3 同款）
    3. ESP-Fi HAR  : 2240 样本，7 类，52 子载波（ESP32-C3）

统一设计:
    · 标签空间 9 类: empty/walk/run/turn/jump/wave/squat/fall/sit
    · 子载波统一 64（52 补零到 64）
    · 时间统一：降采样到 ~50 Hz 有效采样率，窗口 100 帧 ≈ 2 秒
    · 域标签：ours-P1 / ours-P2 / 3DO-d1..d3 / ESP-Fi-env1..4 → 共 9 个域
"""
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import warnings
warnings.filterwarnings("ignore")

import os
import glob
import numpy as np
import torch

import config
from torch.utils.data import Dataset

# ---------- 统一标签 ----------
UNIFIED = ["empty", "walk", "run", "turn", "jump",
           "wave", "squat", "fall", "sit"]
UNIFIED_CN = ["无人", "行走", "跑步", "转身", "跳跃",
              "挥手", "蹲下", "跌倒", "坐着"]
U2I = {k: i for i, k in enumerate(UNIFIED)}
N_CLASS = len(UNIFIED)

# 我们的 CSV 目录名 → 统一标签
OUR_MAP = {"empty": "empty", "walk": "walk", "run": "run", "turn": "turn",
           "jump": "jump", "wave": "wave", "squat": "squat", "fall": "fall"}
# 3DO 目录前缀 → 统一标签
D3_MAP = {"b": "walk", "l": "fall", "s": "sit"}
# ESP-Fi 类别号 → 统一标签（README 有错，此处为实测正确映射）
ESP_MAP = {1: "run", 2: "walk", 3: "jump", 4: "squat",
           5: "wave", 6: "turn", 7: "fall"}

# ---------- 统一形状 ----------
N_SUB = config.N_SUB          # 目标子载波数（config 单一真源）
# 一流水准配置：保留 100 Hz 有效采样率（WiFlexFormer 同级别）
# ours 200Hz→100Hz(÷2) / 3DO 100Hz→100Hz(÷1) / ESP-Fi 98.5Hz→98.5Hz(÷1)
WIN = config.WIN
# LOS/NLOS 数据集映射（论文 Table 1 的 12 活动归纳到 6 类）
LOSNLOS_DOM_BASE = 9   # 接在已有 9 个域之后
# 注意：lie（躺下）不纳入 —— 2 秒窗口无法与 fall 区分（实测跌倒 0% 识别率）
LOSNLOS_MAP = {"sit": "sit", "fall": "fall",
               "walk": "walk", "turn": "turn", "squat": "squat"}

DS_OUR = config.DS
DS_3DO = 1
DS_ESP = 1


def csibench_norm(x):
    """CSI-Bench 逐时刻子载波功率归一化  x: [T, K]"""
    p = x.astype(np.float32) ** 2
    s = p.sum(axis=1, keepdims=True) + 1e-9
    return p / s


def pad_subcarriers(a, n_sub=N_SUB):
    """把【最后一维】子载波数补零/裁剪到 n_sub（支持 2D/3D）"""
    k = a.shape[-1]
    if k == n_sub:
        return a
    if k > n_sub:
        return a[..., :n_sub]
    pad_shape = a.shape[:-1] + (n_sub - k,)
    return np.concatenate([a, np.zeros(pad_shape, dtype=a.dtype)], axis=-1)


def to_windows(amp, ds, win=WIN):
    """降采样后切成窗口，返回 [n_win, win, K]"""
    a = amp[::ds]
    if len(a) < win:
        return None
    n = (len(a) - win) // win + 1
    out = np.stack([a[i * win:(i + 1) * win] for i in range(n)])
    return out


# ============================================================
# 加载器：三个数据源
# ============================================================
def load_ours(raw_dir="raw"):
    """我们的数据 → (amp[n,100,64], act[n], dom[n])"""
    from csi_io import load_csi_csv
    X, y, d, tag_list = [], [], [], []
    DOM_P1, DOM_P2 = 0, 1
    for sess, dom in (("p1", DOM_P1), ("p2", DOM_P2)):
        for tag, uni in OUR_MAP.items():
            for f in sorted(glob.glob(os.path.join(raw_dir,
                                                   f"{sess}_{tag}_*.csv"))):
                try:
                    ts, rssi, amp, ph = load_csi_csv(f)
                except Exception:
                    continue
                w = to_windows(amp, DS_OUR)
                if w is None:
                    continue
                w = pad_subcarriers(w)
                X.append(w)
                y.extend([U2I[uni]] * len(w))
                d.extend([dom] * len(w))
                tag_list.extend([f"{sess}/{tag}"] * len(w))
    return (np.concatenate(X) if X else np.zeros((0, WIN, N_SUB), np.float32),
            np.array(y, np.int64), np.array(d, np.int64), tag_list)


def load_3do(cache=r"F:\newwork\refs\3do_cache.npz"):
    """3DO → (amp[n,100,64], act[n], dom[n])"""
    if not os.path.exists(cache):
        return (np.zeros((0, WIN, N_SUB), np.float32),
                np.zeros(0, np.int64), np.zeros(0, np.int64), [])
    z = np.load(cache, allow_pickle=True)
    amp = z["amp"]        # [n, 400, 52]
    act = z["act"]        # 0=walk 1=lie 2=sit
    day = z["day"]        # 0/1/2
    a2u = {0: U2I["walk"], 1: U2I["fall"], 2: U2I["sit"]}

    # 3DO 的 400 帧已经是 100Hz，再降 2 倍 → 200 帧 → 2 个窗口
    X, y, d = [], [], []
    for i in range(len(amp)):
        w = to_windows(amp[i], DS_3DO)
        if w is None:
            continue
        w = pad_subcarriers(w)
        X.append(w)
        y.extend([a2u[int(act[i])]] * len(w))
        d.extend([2 + int(day[i])] * len(w))   # 域 2/3/4
    if not X:
        return (np.zeros((0, WIN, N_SUB), np.float32),
                np.zeros(0, np.int64), np.zeros(0, np.int64), [])
    return np.concatenate(X), np.array(y, np.int64), np.array(d, np.int64), []


def load_espfi(cache=r"F:\newwork\refs\espfi_cache.npz"):
    """ESP-Fi → (amp[n,100,64], act[n], dom[n])"""
    if not os.path.exists(cache):
        return (np.zeros((0, WIN, N_SUB), np.float32),
                np.zeros(0, np.int64), np.zeros(0, np.int64), [])
    z = np.load(cache, allow_pickle=True)
    X0 = z["X"]           # [2240, 950, 52]
    meta = z["meta"]      # [2240, 4] = env, subj, act, trial
    X, y, d = [], [], []
    for i in range(len(X0)):
        env = int(meta[i, 0])
        act = int(meta[i, 2])
        uni = ESP_MAP.get(act)
        if uni is None:
            continue
        w = to_windows(X0[i], DS_ESP)
        if w is None:
            continue
        w = pad_subcarriers(w)
        X.append(w)
        y.extend([U2I[uni]] * len(w))
        d.extend([5 + min(env, 3)] * len(w))   # 域 5~8
    if not X:
        return (np.zeros((0, WIN, N_SUB), np.float32),
                np.zeros(0, np.int64), np.zeros(0, np.int64), [])
    return np.concatenate(X), np.array(y, np.int64), np.array(d, np.int64), []


# ============================================================
class UnifiedDataset(Dataset):
    def __init__(self, X, y, d, normalize=True):
        self.X = X
        self.y = y
        self.d = d
        self.normalize = normalize

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = csibench_norm(self.X[i]) if self.normalize else self.X[i]
        t = torch.from_numpy(x.astype(np.float32))
        t = t.unsqueeze(0).permute(0, 2, 1)     # [1, K, T]
        return t, int(self.y[i]), int(self.d[i]), int(self.d[i])


def load_losnlos(cache_path=None):
    """LOS/NLOS → (amp[n,200,64], act[n], dom[n], subj[n])  3 个新域"""
    import os as _os
    if cache_path is None:
        cache_path = r"F:\newwork\refs\losnlos_cache.npz"
    if not _os.path.exists(cache_path):
        return None, None, None, None
    z = np.load(cache_path, allow_pickle=True)
    X0 = z["X"].astype(np.float32)       # (n, 200, 64) 已经是 100Hz/2秒
    act_i = z["act"]
    env_i = z["env"]
    subj = z["subj"]
    names = [str(x) for x in z["act_names"]]
    exts = [str(x) for x in z["env_names"]]

    X, y, d, s_ = [], [], [], []
    for i in range(len(X0)):
        nm = names[int(act_i[i])]
        uni = LOSNLOS_MAP.get(nm)
        if uni is None:
            continue
        X.append(X0[i])
        y.append(U2I[uni])
        d.append(LOSNLOS_DOM_BASE + int(env_i[i]))
        s_.append(int(subj[i]))
    if not X:
        return None, None, None, None
    print(f"  LOS/NLOS          {len(X)} 窗口  形状 {np.stack(X).shape}")
    return (np.stack(X), np.array(y, np.int64),
            np.array(d, np.int64), np.array(s_, np.int64))


def load_all(verbose=True):
    if verbose:
        print("=" * 72)
        print("加载全部数据源")
        print("=" * 72)
    Xo, yo, do, _ = load_ours()
    Xt, yt, dt, _ = load_3do()
    Xe, ye, de, _ = load_espfi()
    Xl, yl, dl, _ = load_losnlos()

    if verbose:
        rows = [("我们(P1+P2)", Xo, yo, do),
                ("3DO", Xt, yt, dt),
                ("ESP-Fi", Xe, ye, de)]
        if Xl is not None:
            rows.append(("LOS/NLOS", Xl, yl, dl))
        for nm, X, y, d in rows:
            print(f"  {nm:<14} {len(y):>5} 窗口  形状 {X.shape if len(X) else '—'}")
        tot = sum(len(r[2]) for r in rows)
        print(f"  {'合计':<14} {tot:>5} 窗口")

    parts_X = [Xo, Xt, Xe]
    parts_y = [yo, yt, ye]
    parts_d = [do, dt, de]
    if Xl is not None:
        parts_X.append(Xl)
        parts_y.append(yl)
        parts_d.append(dl)

    X = np.concatenate(parts_X).astype(np.float32)  # 保精度
    y = np.concatenate(parts_y)
    d = np.concatenate(parts_d)

    if verbose:
        print()
        print(f"  {'统一类别':<10}{'窗口数':>8}")
        print("  " + "-" * 20)
        for i, cn in enumerate(UNIFIED_CN):
            m = y == i
            if m.sum():
                print(f"  {cn:<10}{m.sum():>8}")
        print()
        print(f"  {'域':<14}{'窗口数':>8}")
        print("  " + "-" * 24)
        dnames = ["我们P1", "我们P2", "3DO-d1", "3DO-d2", "3DO-d3",
                  "ESP-e1", "ESP-e2", "ESP-e3", "ESP-e4",
                  "LOS-E1", "LOS-E2", "NLOS-E3"]
        for i, dn in enumerate(dnames):
            m = d == i
            if m.sum():
                print(f"  {dn:<14}{m.sum():>8}")
    return X, y, d


if __name__ == "__main__":
    X, y, d = load_all()
    print()
    print(f"最终: X {X.shape}  y {y.shape}  d {d.shape}")
    print(f"幅度范围 {X.min():.3f} ~ {X.max():.3f}")
    ds = UnifiedDataset(X[:10], y[:10], d[:10])
    x, a, dd, _ = ds[0]
    print(f"单样本 {tuple(x.shape)}  act={a}  dom={dd}")
    print(f"归一化后每时刻和 ≈ {float(x.sum()/x.shape[2]):.4f}（应为 1.0）")
