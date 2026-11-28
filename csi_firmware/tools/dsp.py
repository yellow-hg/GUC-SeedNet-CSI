# -*- coding: utf-8 -*-
r"""
信号处理工具箱 —— 从 RuView 架构里学来、并且我们真的用得上的部分

包含:
    1. hampel()            —— Hampel 滤波，去掉孤立异常值
    2. coherence_gate()    —— 相干门，判断这次测量可不可信
    3. motion_features()   —— 时间域运动特征（我们验证过最有效的那个）
    4. breathing_rate()    —— 呼吸频率估计（带通 + 零交叉）

设计原则:
    · 不追求复刻 RuView（他们 60 个 WASM 模块、SNN、图神经网络，我们用不上）
    · 只取能立刻提升可靠性、而且在我们硬件上跑得动的部分
"""
import numpy as np

EPS = 1e-9


# ============================================================
# 1. Hampel 滤波
# ============================================================
def hampel(x, k=3, n_sigma=3.0):
    """
    Hampel 滤波：把"偏离邻域中位数太多"的点替换成中位数。

    比均值滤波好，因为它不会被异常值带偏。

    参数:
        x       : 1D 数组
        k       : 半窗口大小（用 ±k 个邻居）
        n_sigma : 阈值 = n_sigma × 1.4826 × MAD

    返回:
        滤波后的数组（同长度）
    """
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n < 2 * k + 1:
        return x.copy()

    out = x.copy()
    for i in range(k, n - k):
        w = x[i - k:i + k + 1]
        med = np.median(w)
        mad = np.median(np.abs(w - med))
        sigma = 1.4826 * mad + EPS
        if abs(x[i] - med) > n_sigma * sigma:
            out[i] = med
    return out


# ============================================================
# 2. 相干门
# ============================================================
QUALITY_OK = "ok"
QUALITY_LOW_FPS = "采样率不足"
QUALITY_BAD_RSSI = "RSSI 异常"
QUALITY_UNSTABLE = "信号抖动过大"
QUALITY_NO_DATA = "无数据"
QUALITY_DRIFT = "环境已变化，需重新校准"


def coherence_gate(rssi_hist, fps, amp_hist=None,
                   min_fps=120.0, rssi_lo=-75, rssi_hi=-30,
                   max_rssi_swing=25.0, calib_rssi=None,
                   max_drift_db=4.0):
    """
    相干门：判断「这一次测量值不值得相信」。

    灵感来自 RuView 的 Coherence Gate —— 信号质量不够时，
    宁可输出「不确定」，也不要输出一个错误的「有人/无人」。

    参数:
        rssi_hist   : 最近若干帧的 RSSI 列表
        fps         : 当前实际采样率
        amp_hist    : 最近的幅度均值列表（可选，用于抖动检测）
        calib_rssi  : 校准时记录的 RSSI（用于检测板子被挪动）

    返回:
        (ok: bool, reason: str)
    """
    if rssi_hist is None or len(rssi_hist) < 5:
        return False, QUALITY_NO_DATA

    if fps < min_fps:
        return False, QUALITY_LOW_FPS

    r = np.asarray(rssi_hist, dtype=np.float64)
    r_mean = float(r.mean())
    if r_mean > rssi_hi:
        return False, QUALITY_BAD_RSSI      # 太强（板子贴太近）
    if r_mean < rssi_lo:
        return False, QUALITY_BAD_RSSI      # 太弱（快丢包了）

    # 漂移检测：RSSI 明显偏离校准值 → 板子被挪动/环境变了
    if calib_rssi is not None and abs(r_mean - calib_rssi) > max_drift_db:
        return False, QUALITY_DRIFT

    swing = float(r.max() - r.min())
    if swing > max_rssi_swing:
        return False, QUALITY_UNSTABLE

    if amp_hist is not None and len(amp_hist) >= 8:
        a = np.asarray(amp_hist, dtype=np.float64)
        # 幅度均值突然跳变 > 50%，多半是有人在动天线/换位置
        rel = np.abs(np.diff(a)) / (np.abs(a[:-1]) + EPS)
        if np.max(rel) > 0.5:
            return False, QUALITY_UNSTABLE

    return True, QUALITY_OK


# ============================================================
# 3. 运动特征（我们实测最有效的那个）
# ============================================================
def motion_features(A, P=None):
    """
    A: (T, K) 幅度矩阵，P: (T, K) 相位矩阵或 None

    返回 dict:
        time_std  : 每个子载波时间标准差的平均   ← 我们验证过的最好指标
        frame_dif : 帧间差分 RMS
        mean_amp  : 平均幅度
        level_shift: 需要外部基线才能算，这里不返回
    """
    A = np.asarray(A, dtype=np.float32)
    if A.ndim != 2 or A.shape[0] < 3:
        return {"time_std": 0.0, "frame_dif": 0.0, "mean_amp": 0.0}

    time_std = float(A.std(axis=0).mean())
    d = np.diff(A, axis=0)
    frame_dif = float(np.sqrt(np.mean(d ** 2)))
    mean_amp = float(A.mean())

    out = {"time_std": time_std, "frame_dif": frame_dif,
           "mean_amp": mean_amp}

    if P is not None:
        Pu = np.unwrap(np.asarray(P, dtype=np.float32), axis=0)
        out["phase_motion"] = float(np.sqrt(np.mean(np.diff(Pu, axis=0) ** 2)))

    return out


# ============================================================
# 4. 呼吸频率估计
# ============================================================
def breathing_rate(sig, fs, lo=0.1, hi=0.5):
    """
    从一段较长的信号里估计呼吸频率（次/分）。

    方法（和 RuView 一致）：带通 0.1~0.5 Hz → 找主频 → 换算 BPM

    参数:
        sig : 1D 信号（建议用去趋势后的相位或幅度均值），长度 ≥ 20 秒
        fs  : 采样率

    返回:
        bpm     : 估计的每分钟呼吸次数（6~30 之间，否则判为不可信）
        quality : 该频段能量占比（0~1，越高越可信）
    """
    sig = np.asarray(sig, dtype=np.float64)
    n = len(sig)
    if n < int(fs * 10):
        return None, 0.0

    s = sig - np.mean(sig)
    win = np.hanning(n)
    spec = np.abs(np.fft.rfft(s * win)) ** 2
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)

    total = spec[1:].sum() + EPS
    band = (freqs >= lo) & (freqs <= hi)
    if band.sum() == 0:
        return None, 0.0

    quality = float(spec[band].sum() / total)
    peak_f = float(freqs[band][np.argmax(spec[band])])
    bpm = peak_f * 60.0

    if not (6.0 <= bpm <= 30.0):
        return None, quality
    return bpm, quality


# ============================================================
# 自测
# ============================================================
if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    print("=" * 60)
    print("信号处理工具箱自测")
    print("=" * 60)

    # 1. Hampel
    x = np.sin(np.linspace(0, 6, 200)) * 5 + 10
    x[50] = 100      # 人为制造一个尖峰
    x[120] = -50
    y = hampel(x)
    print(f"\n[Hampel] 原始最大 {x.max():.1f} → 滤波后 {y.max():.1f}"
          f"   （尖峰被压掉）")
    print(f"         原始最小 {x.min():.1f} → 滤波后 {y.min():.1f}")

    # 2. 相干门
    print("\n[相干门]")
    cases = [
        ("正常", list(np.full(20, -50)), 200.0),
        ("采样率太低", list(np.full(20, -50)), 80.0),
        ("RSSI 太强", list(np.full(20, -28)), 200.0),
        ("RSSI 太弱", list(np.full(20, -80)), 200.0),
        ("抖动过大", list(np.linspace(-30, -70, 20)), 200.0),
        ("无数据", [], 200.0),
    ]
    for name, hist, fps in cases:
        ok, reason = coherence_gate(hist, fps)
        mark = "通过" if ok else "拒绝"
        print(f"  {name:<12} → {mark}（{reason}）")

    # 3. 运动特征
    print("\n[运动特征]")
    rng = np.random.default_rng(0)
    quiet = rng.normal(8, 0.5, (200, 64)).astype(np.float32)
    active = rng.normal(8, 2.5, (200, 64)).astype(np.float32)
    fq = motion_features(quiet)
    fa = motion_features(active)
    print(f"  静止 time_std = {fq['time_std']:.3f}   "
          f"活动 = {fa['time_std']:.3f}   "
          f"倍数 = {fa['time_std']/max(fq['time_std'],EPS):.2f}×")

    # 4. 呼吸
    print("\n[呼吸检测]")
    fs = 100.0
    t = np.arange(0, 40, 1.0 / fs)
    for bpm_true in [12, 18, 24]:
        sig = (np.sin(2 * np.pi * (bpm_true / 60.0) * t)
               + 0.3 * rng.normal(0, 1, len(t)))
        bpm, q = breathing_rate(sig, fs)
        got = f"{bpm:.1f}" if bpm else "无效"
        print(f"  真实 {bpm_true:>2} BPM → 估计 {got:>5} BPM  "
              f"（频带能量占比 {q*100:.1f}%）")

    print("\n" + "=" * 60)
