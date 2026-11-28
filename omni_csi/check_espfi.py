# -*- coding: utf-8 -*-
"""核对 ESP-Fi 缓存与官方 .mat 是否一致，并核对动作号-文件夹映射。"""
import sys, glob, os
import numpy as np
import scipy.io as sio

sys.path.insert(0, r"F:\newwork")
z = np.load(r"F:\newwork\refs\espfi_cache.npz", allow_pickle=True)
X, meta = z["X"], z["meta"]

root = r"F:\newwork\refs\ESP-Fi-HAR\Model Code\Data"
for split in ["train_amp", "test_amp"]:
    print("=" * 80, split)
    for act in ["arm_wave", "fall", "jump", "run", "squat", "turn", "walk"]:
        fs = sorted(glob.glob(os.path.join(root, split, act, "*.mat")))[:1]
        if not fs:
            continue
        f = fs[0]
        name = os.path.basename(f)[:-4]
        e, s, a, t = [int(v) for v in name.split("-")]
        idx = np.where((meta[:, 0] == e) & (meta[:, 1] == s) & (meta[:, 2] == a) & (meta[:, 3] == t))[0]
        mat = sio.loadmat(f)["CSIamp"].astype(np.float32)
        if mat.shape == (52, 950):
            mat = mat.T
        print(f"{act:9s} {name:10s} idx={idx.tolist()} mat={mat.shape} cache={X[idx[0]].shape if len(idx) else None}")
        if len(idx):
            c = X[idx[0], :950, :52].astype(np.float32)
            # 比较若干统计量
            print(f"   mat mean/std {mat.mean():.3f}/{mat.std():.3f}  cache mean/std {c.mean():.3f}/{c.std():.3f}")
            print(f"   corr per-subcarrier mean {np.mean([np.corrcoef(mat[:,k],c[:,k])[0,1] for k in range(52)]):.3f}")
