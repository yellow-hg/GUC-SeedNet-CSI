"""真实录制上的判据评测（纯标准库）。

    python -m watchman_life probe --raw csi_firmware/tools/raw

这份模块存在的理由：**"有人无人"必须拿真实录制说话，不能靠合成数据自证。**
它直接读 `csi_firmware/tools/raw/*.csv`，把三种判据放在同一张表里比较：

    A 平均幅度比      —— 现有闸门（ratio ∉ [lo, hi]）
    B 逐子载波受影响比例
    C A 或 B

并单独报空场假阳性。空场假阳性 = 把"没人"说成"有人"，会让"整天没人"这类
异常永远出不来；有人漏检 = 把"有人"说成"没人"，会直接变成"没起床"的误报。
两个方向都要看，只看检出率是不够的。

不依赖 numpy / pandas：树莓派上没有任何科学计算包也能跑。
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import Sequence

from .gate import (
    Calibration,
    SubcarrierBaseline,
    calibrate_empty,
    calibrate_subcarrier,
    classify_with_calibration,
    classify_with_subcarrier,
)

DEFAULT_WIN = 200  # 200 帧 @100Hz = 2 秒
DEFAULT_DEV_THR = 0.15
DEFAULT_CLASSES = ("empty", "walk", "squat", "turn", "wave", "fall")


@dataclass(slots=True)
class ClassMetric:
    name: str
    n_files: int = 0
    n_windows: int = 0
    a_rate: float = 0.0
    b_rate: float = 0.0
    c_rate: float = 0.0
    zero_files: int = 0

    def to_dict(self) -> dict:
        return {
            "class": self.name,
            "files": self.n_files,
            "windows": self.n_windows,
            "amp_gate": round(self.a_rate, 4),
            "subcarrier": round(self.b_rate, 4),
            "combined": round(self.c_rate, 4),
            "zero_detection_files": self.zero_files,
        }


@dataclass(slots=True)
class ProbeReport:
    raw_dir: str = ""
    win: int = DEFAULT_WIN
    dev_thr: float = DEFAULT_DEV_THR
    n_empty_files: int = 0
    n_empty_windows: int = 0
    baseline_amp: float = 0.0
    empty_fp: dict[str, float] = field(default_factory=dict)
    classes: list[ClassMetric] = field(default_factory=list)
    subcarrier_usable: bool = True
    note: str = ""

    def to_dict(self) -> dict:
        return {
            "raw_dir": self.raw_dir,
            "win": self.win,
            "dev_thr": self.dev_thr,
            "n_empty_files": self.n_empty_files,
            "n_empty_windows": self.n_empty_windows,
            "baseline_amp": round(self.baseline_amp, 4),
            "subcarrier_usable": self.subcarrier_usable,
            "empty_false_positive": {k: round(v, 4) for k, v in self.empty_fp.items()},
            "classes": [c.to_dict() for c in self.classes],
            "note": self.note,
        }


# ---------------------------------------------------------------- CSV 解析


def read_windows(path: str | Path, win: int = DEFAULT_WIN) -> list[list[float]]:
    """CSV → 每窗的逐子载波平均幅度。

    兼容两种列格式（与 `csi_firmware/tools/csi_io.py` 一致）：
    * 数据列数 == n_sub：直接是幅度；
    * 数据列数 == 2*n_sub：I,Q 交替，取模。
    """
    rows: list[list[float]] = []
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        for raw in csv.reader(f):
            if len(raw) < 5:
                continue
            try:
                n_sub = int(float(raw[3]))
                vals = [float(x) for x in raw[4:]]
            except (ValueError, IndexError):
                continue
            if n_sub <= 0:
                continue
            if len(vals) == n_sub:
                rows.append(vals)
            elif len(vals) == 2 * n_sub:
                rows.append(
                    [
                        (vals[2 * k + 1] ** 2 + vals[2 * k] ** 2) ** 0.5
                        for k in range(n_sub)
                    ]
                )
    if not rows:
        return []

    out: list[list[float]] = []
    n_sub = len(rows[0])
    for i in range(0, len(rows) - win + 1, win):
        chunk = rows[i : i + win]
        out.append([sum(r[k] for r in chunk) / len(chunk) for k in range(n_sub)])
    return out


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


# ---------------------------------------------------------------- 评测


def run_probe(
    raw_dir: str | Path,
    *,
    prefix: str = "p1",
    win: int = DEFAULT_WIN,
    dev_thr: float = DEFAULT_DEV_THR,
    classes: Sequence[str] = DEFAULT_CLASSES,
) -> ProbeReport:
    """在真实录制上评测三种判据。"""
    raw = Path(raw_dir)
    rep = ProbeReport(raw_dir=str(raw), win=win, dev_thr=dev_thr)

    # ---- 空场：建立两种基线
    empty_files = sorted(raw.glob(f"{prefix}_empty_*.csv"))
    empty_windows: list[list[float]] = []
    for f in empty_files:
        try:
            empty_windows.extend(read_windows(f, win))
        except OSError:
            continue
    if not empty_windows:
        rep.note = f"没有找到 {prefix}_empty_*.csv，无法建立基线"
        return rep

    rep.n_empty_files = len(empty_files)
    rep.n_empty_windows = len(empty_windows)
    rep.baseline_amp = median([_mean(w) for w in empty_windows])

    amp_cal = calibrate_empty(
        [sum(w) / len(w) for w in empty_windows], room=prefix
    )
    sub_cal = calibrate_subcarrier(empty_windows, room=prefix, dev_thr=dev_thr)

    def classify(ratio, window) -> tuple[str, str, str]:
        bar = amp_cal.baseline_amp
        r = ratio / bar if bar else 0.0
        a = classify_with_calibration(r, amp_cal)
        b = "present" if (sub_cal.usable and sub_cal.is_present(window)) else "absent"
        c = classify_with_subcarrier(r, amp_cal, window, sub_cal)
        return a, b, c

    # ---- 空场假阳性
    a_hit = b_hit = c_hit = 0
    for w in empty_windows:
        a, b, c = classify(sum(w) / len(w), w)
        a_hit += a == "present"
        b_hit += b == "present"
        c_hit += c == "present"
    n = len(empty_windows)
    rep.empty_fp = {
        "amp_gate": a_hit / n,
        "subcarrier": b_hit / n,
        "combined": c_hit / n,
    }

    # ---- 各类
    for name in classes:
        if name == "empty":
            continue
        files = sorted(raw.glob(f"{prefix}_{name}_*.csv"))
        m = ClassMetric(name=name, n_files=len(files))
        a_sum = b_sum = c_sum = 0
        cnt = 0
        per_file_present: list[bool] = []

        for f in files:
            try:
                wins = read_windows(f, win)
            except OSError:
                continue
            if not wins:
                continue
            cnt += len(wins)
            any_present = False
            for w in wins:
                a, b, c = classify(sum(w) / len(w), w)
                a_sum += a == "present"
                b_sum += b == "present"
                c_sum += c == "present"
                any_present = any_present or c == "present"
            per_file_present.append(any_present)

        m.n_windows = cnt
        m.a_rate = a_sum / cnt if cnt else 0.0
        m.b_rate = b_sum / cnt if cnt else 0.0
        m.c_rate = c_sum / cnt if cnt else 0.0
        m.zero_files = sum(1 for p in per_file_present if not p)
        rep.classes.append(m)

    rep.subcarrier_usable = sub_cal.usable
    rep.note = (
        f"空场基线 {amp_cal.baseline_amp:.3f}，判定区间 "
        f"[{amp_cal.lo:.3f}, {amp_cal.hi:.3f}]；{sub_cal.note}"
    )
    return rep


def render_report(rep: ProbeReport) -> str:
    """人读的表。"""
    L: list[str] = []
    L.append(f"# 真实录制判据评测（{rep.raw_dir}，窗 {rep.win} 帧）")
    L.append("")
    L.append(f"- 空场：{rep.n_empty_files} 段 / {rep.n_empty_windows} 窗")
    L.append(f"- {rep.note}")
    L.append("")
    L.append("| 类别 | 段 | 窗 | A 平均幅度比 | B 逐子载波 | C A或B | C 零检出段 |")
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    L.append(
        f"| **空场（假阳性）** | {rep.n_empty_files} | {rep.n_empty_windows} | "
        f"{rep.empty_fp.get('amp_gate', 0):.2%} | {rep.empty_fp.get('subcarrier', 0):.2%} | "
        f"{rep.empty_fp.get('combined', 0):.2%} | — |"
    )
    for c in rep.classes:
        L.append(
            f"| {c.name} | {c.n_files} | {c.n_windows} | {c.a_rate:.1%} | "
            f"{c.b_rate:.1%} | {c.c_rate:.1%} | {c.zero_files} |"
        )
    L.append("")
    L.append(
        "> A 空场 0% 假阳性 = 不会把空房说成有人；"
        "C 零检出段 = 整段录制一条 present 都没有（产品上就是「人在屋里但系统说没人」）。"
    )
    if not rep.subcarrier_usable:
        L.append(">")
        L.append(
            "> ⚠️ **本组数据的逐子载波判据已停用**（原因见上方说明）。"
            "此时 B/C 列等于 A，不是漏算——继续用它只会制造假阳性或永远判不出人。"
            "换位置/换高度后必须重新校准空场；这是本项目一贯的结论。"
        )
    L.append("")
    return "\n".join(L)
