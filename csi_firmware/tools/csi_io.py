# -*- coding: utf-8 -*-
r"""
CSI 数据统一读写模块

支持两种 CSV 格式:

    旧格式（只有幅度）：
        frame_id, timestamp, rssi, n_sub, amp0..amp(N-1)
        列数 = 4 + N

    新格式（完整 I/Q，保留相位）：
        frame_id, timestamp, rssi, n_sub, I0,Q0,I1,Q1,...,I(N-1),Q(N-1)
        列数 = 4 + 2N

自动识别：看 (列数-4) 是否等于 n_sub（旧）还是 2*n_sub（新）。

用法:
    from csi_io import load_csi_csv, parse_csi_line
    ts, rssi, amp, phase, iq = load_csi_csv(path)
"""
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


def parse_csi_line(line):
    """
    解析一行串口数据: CSI,<rssi>,<len>,<hex>
    返回 (rssi, iq[int8 数组, 长度 len]) 或 None
    注意：iq 是原始的 imag/real 交替字节，len 应为偶数
    """
    if not line.startswith("CSI,"):
        return None
    parts = line.split(",", 3)
    if len(parts) < 4:
        return None
    try:
        rssi = int(parts[1])
        n_bytes = int(parts[2])
        hexs = parts[3].strip()
    except ValueError:
        return None
    if len(hexs) < n_bytes * 2:
        n_bytes = len(hexs) // 2
    if n_bytes <= 0:
        return None
    try:
        raw = bytes.fromhex(hexs[:n_bytes * 2])
    except ValueError:
        return None
    arr = np.frombuffer(raw, dtype=np.int8)
    if arr.size % 2:
        arr = arr[:-1]
    return rssi, arr


def iq_to_amp_phase(iq):
    """
    把 imag/real 交替的 int8 数组转成 (幅度, 相位)
    iq: [imag0, real0, imag1, real1, ...]
    """
    a = np.asarray(iq, dtype=np.float32)
    if a.size % 2:
        a = a[:-1]
    a = a.reshape(-1, 2)
    imag = a[:, 0]
    real = a[:, 1]
    amp = np.sqrt(real ** 2 + imag ** 2)
    phase = np.arctan2(imag, real)
    return amp, phase


def load_csi_csv(path, want_phase=False):
    """
    读一个 CSI CSV，自动识别格式。

    返回:
        ts   : 时间戳（秒）
        rssi : 信号强度
        amp  : (T, N) 幅度矩阵
        phase: (T, N) 相位矩阵；旧格式时为 None
    """
    # 关键：我们的 CSV 没有表头，必须 header=None，否则第一行会被当表头吃掉
    df = pd.read_csv(path, header=None)
    df = df.dropna(axis=0, how="any").reset_index(drop=True)
    if len(df) == 0:
        raise ValueError(f"文件为空: {path}")

    ts = df.iloc[:, 1].values.astype(float)
    rssi = df.iloc[:, 2].values.astype(float)
    n_sub = int(df.iloc[:, 3].values[0])
    data = df.iloc[:, 4:].values.astype(np.float32)

    ncol = data.shape[1]

    if ncol == n_sub:
        # 旧格式：幅度
        return ts, rssi, data, None

    if ncol == 2 * n_sub:
        # 新格式：I,Q 交替
        iq = data.reshape(len(data), n_sub, 2)
        imag = iq[:, :, 0]
        real = iq[:, :, 1]
        amp = np.sqrt(real ** 2 + imag ** 2)
        phase = np.arctan2(imag, real) if want_phase else None
        return ts, rssi, amp, phase

    # 兜底：按 ncol 当幅度，但 n_sub 对不上
    raise ValueError(
        f"列数不匹配: 数据列 {ncol}, n_sub {n_sub}"
        f"（应为 {n_sub} 或 {2*n_sub}）: {path}")


def detect_format(path, n_rows=20):
    """快速判断一个文件的格式，只读前几行"""
    try:
        df = pd.read_csv(path, nrows=n_rows, header=None)
        n_sub = int(df.iloc[0, 3])
        ncol = df.shape[1] - 4
        if ncol == n_sub:
            return "amp"
        if ncol == 2 * n_sub:
            return "iq"
        return f"unknown(cols={ncol+4}, n_sub={n_sub})"
    except Exception as e:
        return f"error: {e}"


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: python csi_io.py <文件.csv>")
        print("     检查格式并打印统计")
        sys.exit(0)
    p = sys.argv[1]
    print(f"文件: {p}")
    print(f"格式: {detect_format(p)}")
    ts, rssi, amp, phase = load_csi_csv(p, want_phase=True)
    fs = len(ts) / (ts[-1] - ts[0]) if ts[-1] > ts[0] else 0
    print(f"帧数: {len(ts)}   采样率: {fs:.1f} Hz")
    print(f"子载波: {amp.shape[1]}")
    print(f"RSSI: {rssi.mean():.1f} dBm")
    print(f"幅度: 均值 {amp.mean():.2f}  范围 [{amp.min():.1f}, {amp.max():.1f}]")
    if phase is not None:
        print(f"相位: 范围 [{phase.min():.2f}, {phase.max():.2f}] rad")
    else:
        print("相位: 无（旧格式，只有幅度）")
