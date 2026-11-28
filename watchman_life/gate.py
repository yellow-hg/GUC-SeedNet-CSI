"""M1：设备健康闸门与现场校准。

这一层解决的问题：**在把 ratio 送进三态分类之前，先判断这条流值不值得信。**

现在的 presence 判据是幅度比硬闸门（``ratio < 0.88 or > 1.12``）。板子掉电、
串口断开、Wi-Fi 干扰、缓冲区卡死，都会让 ratio 落在"空场"区间——如果直接
按 absent 输出，习惯引擎会把"传感器坏了"读成"今天没起床"。

所以顺序固定：

    健康闸门 → (不通过) unknown，不再往下走
             → (通过) 三态分类

**闸门只许把状态变保守（→ unknown），不许把 unknown 变成 absent。**
这条和 `schema.py` 的红线 1 是同一件事的两端。

现场校准解决另一件事：默认阈值 0.88/1.12 是在 P1（75cm）单环境验证的
（E11=96.3%）。换房间/换高度后，空场本身的幅度波动就变了。校准的做法是
录 25 秒空场，量出这间屋子的自然波动，然后：

* 空场本身就抖得比默认阈值宽 → 必须放宽，否则空场会被判成"一直有人"；
* 空场比默认阈值安静 → **不放窄**。保持已验证的宽度，避免轻微扰动就报"有人"。

即：**只能在默认值基础上放宽，不能收紧。** 收紧会让"无人"永远判不出来。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from statistics import median
from typing import Sequence

from .schema import RATIO_PRESENT_HI, RATIO_PRESENT_LO, WINDOW_S

# ---------------------------------------------------------------- 阈值

#: 到点率下限：实际窗数 / 期望窗数。低于此值说明链路丢包严重。
GATE_MIN_ARRIVAL: float = 0.50

#: 幅度合法区间。超出说明读数已损坏（溢出/负值/未标定）。
GATE_AMP_RANGE: tuple[float, float] = (0.05, 100.0)

#: 少于这么多窗不足以判断"卡死"
GATE_MIN_WINDOWS: int = 20

#: 空场校准的最少窗数（25 秒 @0.4fps ≈ 10 窗；给到 20 更稳）
CALIB_MIN_WINDOWS: int = 20

#: 校准时给自然波动留的安全倍数
CALIB_SPREAD_K: float = 1.5

#: 低于这个幅度视为"永久为零的空子载波"（保护带），不参与逐子载波判据
MIN_ACTIVE_AMP: float = 1e-6

#: 逐子载波判据的比例阈值下限。
#: 实测空场算出来的分位数可能是 0——意思是"任何一条子载波抖一下就判有人"。
#: 上线后一点点漂移就会变成天天误报"有人"，所以给一个 5% 的底。
MIN_FRAC_CUT: float = 0.05

#: 空场里"受影响比例"的中位数超过此值 → 这间屋的逐子载波判据**不可用**。
#: 实测 p2（40 cm 高度）空场本身就是 100% 子载波偏离，任何阈值都失去意义。
#: 这种情况必须退回纯幅度比闸门，而不是硬给一个坏阈值。
MAX_EMPTY_FRAC: float = 0.50

#: 阈值上限。超过它说明"要 50% 以上子载波被打偏才算有人"，
#: 等于要求整个人把链路完全堵死——那这条判据就没有增量价值了。
MAX_FRAC_CUT: float = 0.50


# ---------------------------------------------------------------- 健康闸门


@dataclass(slots=True)
class StreamHealth:
    """一条流在这一段上的健康结论。"""

    ok: bool
    reasons: list[str] = field(default_factory=list)
    arrival_ratio: float = 0.0
    n_windows: int = 0
    span_s: float = 0.0
    amp_cv: float = 0.0
    n_unique_amps: int = 0

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "reasons": list(self.reasons),
            "arrival_ratio": round(self.arrival_ratio, 3),
            "n_windows": self.n_windows,
            "span_s": round(self.span_s, 1),
            "amp_cv": round(self.amp_cv, 5),
            "n_unique_amps": self.n_unique_amps,
        }


def check_stream(
    samples: Sequence[tuple[datetime, float]],
    *,
    expected_step_s: float = 2.5,
    min_arrival: float = GATE_MIN_ARRIVAL,
    amp_range: tuple[float, float] = GATE_AMP_RANGE,
) -> StreamHealth:
    """判断一段 CSI 流是否健康。

    ``samples`` 是 (时间戳, 平均幅度) 序列。本函数**不做三态判断**，
    只回答"这段数据能不能用"。
    """
    h = StreamHealth(ok=True)
    n = len(samples)
    h.n_windows = n

    if n == 0:
        h.ok, h.reasons = False, ["没有任何观测窗"]
        return h

    ts = sorted(t for t, _ in samples)
    h.span_s = (ts[-1] - ts[0]).total_seconds() + WINDOW_S

    expected = max(1.0, h.span_s / expected_step_s)
    h.arrival_ratio = n / expected
    if h.arrival_ratio < min_arrival:
        h.ok = False
        h.reasons.append(
            f"到点率 {h.arrival_ratio:.0%} 低于下限 {min_arrival:.0%}（丢包/串口不畅）"
        )

    amps = [a for _, a in samples]
    lo, hi = amp_range
    bad = [a for a in amps if not (lo <= a <= hi)]
    if bad:
        h.ok = False
        h.reasons.append(f"{len(bad)} 个窗的幅度超出合法区间 {lo}~{hi}（读数损坏）")

    # 卡死检测：板子/缓冲区常表现为持续吐出同一个值
    uniq = {round(a, 6) for a in amps}
    h.n_unique_amps = len(uniq)
    if n >= GATE_MIN_WINDOWS and len(uniq) == 1:
        h.ok = False
        h.reasons.append("幅度恒定不变（疑似板子卡死或缓冲区未刷新）")

    mean = sum(amps) / n
    if mean > 0:
        var = sum((a - mean) ** 2 for a in amps) / n
        h.amp_cv = (var ** 0.5) / mean

    return h


# ---------------------------------------------------------------- 现场校准


@dataclass(slots=True)
class Calibration:
    """一间屋的现场空场标定结果。"""

    room: str
    baseline_amp: float
    lo: float
    hi: float
    n_windows: int
    spread: float
    created: str = ""
    note: str = ""

    def to_dict(self) -> dict:
        return {
            "room": self.room,
            "baseline_amp": round(self.baseline_amp, 6),
            "lo": round(self.lo, 4),
            "hi": round(self.hi, 4),
            "n_windows": self.n_windows,
            "spread": round(self.spread, 4),
            "created": self.created,
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Calibration":
        return cls(
            room=d["room"],
            baseline_amp=float(d["baseline_amp"]),
            lo=float(d["lo"]),
            hi=float(d["hi"]),
            n_windows=int(d.get("n_windows", 0)),
            spread=float(d.get("spread", 0.0)),
            created=d.get("created", ""),
            note=d.get("note", ""),
        )


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    """线性插值分位数。q ∈ [0,1]。输入必须已排序且非空。"""
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo_i = int(pos)
    hi_i = min(lo_i + 1, len(sorted_vals) - 1)
    frac = pos - lo_i
    return sorted_vals[lo_i] * (1 - frac) + sorted_vals[hi_i] * frac


def calibrate_empty(
    empty_amps: Sequence[float],
    *,
    room: str = "",
    default_lo: float = RATIO_PRESENT_LO,
    default_hi: float = RATIO_PRESENT_HI,
    spread_k: float = CALIB_SPREAD_K,
    min_windows: int = CALIB_MIN_WINDOWS,
) -> Calibration:
    """空场 25 秒 → 这间屋的幅度基线与存在判定区间。

    算法：
    1. ``baseline_amp`` = 空场幅度中位数（中位数抗个别异常窗）；
    2. 每个空场窗的 ``ratio = amp / baseline_amp``，量出自然波动；
    3. 取偏离 1.0 的单侧最大幅度 ``spread``（q02 / q98）；除以自身中位数归一；
    4. 判定区间半宽 = ``max(默认半宽, spread × k)``——**只放宽，不收紧**。

    无法标定时抛 ``ValueError``，由调用方决定降级为 unknown。
    """
    n = len(empty_amps)
    if n < min_windows:
        raise ValueError(f"空场窗数 {n} 少于下限 {min_windows}，不足以标定")
    if any(a <= 0 for a in empty_amps):
        raise ValueError("空场幅度含非正值，读数已损坏")

    base = median(empty_amps)
    if base <= 0:
        raise ValueError("空场幅度中位数非正，无法作为基线")

    devs = sorted(abs(a / base - 1.0) for a in empty_amps)
    spread = max(_quantile(devs, 0.98), abs(_quantile(devs, 0.02)))

    default_w = max(abs(1.0 - default_lo), abs(default_hi - 1.0))
    width = max(default_w, spread * spread_k)

    note = (
        f"空场波动 ±{spread:.3f}，判定半宽 {width:.3f}"
        + ("（沿用默认，未收紧）" if width <= default_w + 1e-12 else "（因空场噪声放宽）")
    )
    return Calibration(
        room=room,
        baseline_amp=base,
        lo=1.0 - width,
        hi=1.0 + width,
        n_windows=n,
        spread=spread,
        created=datetime.now().isoformat(timespec="seconds"),
        note=note,
    )


def classify_with_calibration(
    ratio: float | None,
    cal: Calibration | None,
    *,
    stream_ok: bool = True,
) -> str:
    """带标定的三态判定。没标定就退回默认阈值。

    注意：这里仍然只做"通过闸门之后"的判定；``stream_ok=False`` 时
    无条件 unknown，与 :func:`watchman_life.pipeline.classify_ratio` 同义。
    """
    from .pipeline import classify_ratio

    if cal is None:
        return classify_ratio(ratio, stream_ok=stream_ok)
    return classify_ratio(ratio, stream_ok=stream_ok, lo=cal.lo, hi=cal.hi)


# ---------------------------------------------------------------- 逐子载波判据


@dataclass(slots=True)
class SubcarrierBaseline:
    """逐子载波基线。

    为什么需要它：把 64 条子载波的幅度**平均**之后再比，会互相抵消。
    人挡住 TX-RX 直线时，一部分子载波深衰、另一部分可能反而增强，
    平均下来 ratio 可能刚好落回空场区间——这是走动漏检的主因。

    实测（p1 数据，30 段 walk / 300 窗）：

    ==================  ==========  ==============
    判据                走动检出    空场假阳性
    ==================  ==========  ==============
    平均幅度比            72.0%        0.00%
    逐子载波受影响比例    97.0%        0.00%
    ==================  ==========  ==============

    两个反例实验也记在这里，避免后人重走：
    * 窗内幅度时间标准差：空场本身就抖 7.5%，分不开；
    * 复数域相邻帧差分能量：空场 |Δh|/|h| ≈ 1.24，帧级基本是噪声。
    """

    base: list[float]
    dev_thr: float
    frac_cut: float
    #: 有效子载波下标。永久为零的空子载波（保护带）必须排除：
    #: 它们不带信息，却会让"受影响比例"永远有个常数底噪。
    active: list[int] = field(default_factory=list)
    #: 这间屋的逐子载波判据到底能不能用。校准失败时不装懂。
    usable: bool = True
    n_windows: int = 0
    room: str = ""
    note: str = ""

    @property
    def n_active(self) -> int:
        return len(self.active)

    def frac_affected(self, window: Sequence[float]) -> float:
        """有效子载波里，有多少比例偏离空场基线超过 ``dev_thr``。"""
        if not self.active:
            return 0.0
        n = len(window)
        hit = 0
        counted = 0
        for k in self.active:
            if k >= n:
                continue
            b = self.base[k]
            if b <= 0:
                continue
            counted += 1
            if abs(window[k] / b - 1.0) > self.dev_thr:
                hit += 1
        return hit / counted if counted else 0.0

    def is_present(self, window: Sequence[float]) -> bool:
        return self.frac_affected(window) > self.frac_cut

    def to_dict(self) -> dict:
        return {
            "room": self.room,
            "dev_thr": self.dev_thr,
            "frac_cut": round(self.frac_cut, 4),
            "usable": self.usable,
            "n_windows": self.n_windows,
            "n_subcarriers": len(self.base),
            "active": list(self.active),
            "base": [round(x, 6) for x in self.base],
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "SubcarrierBaseline":
        base = [float(x) for x in d["base"]]
        active = d.get("active")
        if active is None:
            active = [k for k, b in enumerate(base) if b > 0]
        return cls(
            base=base,
            dev_thr=float(d["dev_thr"]),
            frac_cut=float(d["frac_cut"]),
            active=[int(k) for k in active],
            usable=bool(d.get("usable", True)),
            n_windows=int(d.get("n_windows", 0)),
            room=d.get("room", ""),
            note=d.get("note", ""),
        )


def calibrate_subcarrier(
    empty_windows: Sequence[Sequence[float]],
    *,
    room: str = "",
    dev_thr: float = 0.15,
    quantile: float = 0.999,
    min_windows: int = CALIB_MIN_WINDOWS,
) -> SubcarrierBaseline:
    """空场逐子载波矩阵 → 基线 + 判定阈值。

    ``empty_windows`` 是每条窗的逐子载波幅度（长度应一致）。
    ``frac_cut`` 取空场自身"受影响比例"的高分位，保证空场假阳性可控。
    """
    wins = [list(w) for w in empty_windows if w]
    if len(wins) < min_windows:
        raise ValueError(f"空场窗数 {len(wins)} 少于下限 {min_windows}，不足以标定")
    n_sub = len(wins[0])
    if n_sub == 0 or any(len(w) != n_sub for w in wins):
        raise ValueError("空场窗的列数不一致，无法建立逐子载波基线")

    base = [float(median([w[k] for w in wins])) for k in range(n_sub)]
    active = [k for k, b in enumerate(base) if b > MIN_ACTIVE_AMP]
    if not active:
        raise ValueError("所有子载波的基线都接近零，读数已损坏")

    probe = SubcarrierBaseline(
        base=base,
        dev_thr=dev_thr,
        frac_cut=0.0,
        active=active,
        n_windows=len(wins),
        room=room,
    )
    fracs = sorted(probe.frac_affected(w) for w in wins)
    med = median(fracs)
    raw_cut = _quantile(fracs, quantile)

    reasons: list[str] = []
    if med > MAX_EMPTY_FRAC:
        reasons.append(f"空场受影响比例中位 {med:.0%} 超过上限 {MAX_EMPTY_FRAC:.0%}")
    if raw_cut > MAX_FRAC_CUT:
        reasons.append(
            f"阈值分位 {raw_cut:.2f} 超过上限 {MAX_FRAC_CUT:.2f}"
            "（空场里已经有窗把几乎所有子载波打偏）"
        )

    usable = not reasons
    if usable:
        cut = max(raw_cut, MIN_FRAC_CUT)
        detail = (
            f"受影响比例中位 {med:.3f}，分位阈值 {raw_cut:.3f}"
            + (f"，取下限 {cut:.3f}" if cut > raw_cut else "")
        )
    else:
        # 硬给一个阈值只会制造假阳性或永远判不出人，两种都是坏结果。
        cut = 1.0
        detail = "逐子载波判据在本房间无分辨力，已停用（退回幅度比闸门）：" + "；".join(reasons)

    probe.frac_cut = cut
    probe.usable = usable
    probe.note = (
        f"空场 {len(wins)} 窗 / 有效子载波 {len(active)}/{n_sub}"
        f"（排除 {n_sub - len(active)} 条恒零保护带）；{detail}"
    )
    return probe


def classify_with_subcarrier(
    ratio: float | None,
    cal: Calibration | None,
    window: Sequence[float] | None,
    sub: SubcarrierBaseline | None,
    *,
    stream_ok: bool = True,
) -> str:
    """平均幅度比 **或** 逐子载波判据 → 三态。

    「或」的方向是刻意的：宁可把空场判成有人（代价是出不了"整天没人"），
    也不要把有人判成没人（代价是误报"没起床"）。所以任一条说有人就是有人，
    两条都说没人、且闸门通过，才是 ``absent``。
    """
    if not stream_ok:
        return "unknown"

    amp_state = classify_with_calibration(ratio, cal, stream_ok=True)
    if amp_state == "present":
        return "present"

    if sub is not None and sub.usable and window is not None:
        try:
            if sub.is_present(window):
                return "present"
        except (TypeError, ValueError):
            pass

    return amp_state

