"""M2：习惯自主学习的基线层。

用户要的是这种效果：*"他每天早上 6 点准时起床，但是某一天没有，就上报有问题。"*

要让这句话成立，需要三件事：
1. 一条"起床时刻"的可靠时间序列（M0 的 `out_of_bed` 提供）；
2. 一个**不会被异常日带偏**的基线估计；
3. 一个明确的"学够了没有"的闸门。

本模块负责 2 和 3。

## 为什么用中位数 + MAD，不用均值 ± 标准差

均值与标准差自己就会被异常日污染：连续十天里有两天老人病倒没起床，这两天的
起床时间会被均值和方差各吃一口，把"病倒"学成"正常"。中位数只看排序位置，
MAD（绝对中位差）同理，一天异常不会把尺度撑大。

    sigma = 1.4826 × MAD        # 稳健标准差（正态下与标准差一致）
    z     = (x − median) / sigma

**MAD 可能为 0**（十天里起床时刻精确到分钟都一样）。此时 sigma=0，
z 会发散到无穷，任何一点波动都会被判成异常。所以每个指标都带一个
``sigma_floor`` 作下限——这既是数值保护，也是业务口径：起床时间的
自然抖动不可能小于几分钟。

## 冷启动闸门

**不足 14 个可信日，`ready=False`，不得判异常。**

三天数据就敢报警，结果只能是制造噪音，然后被家属关掉。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from statistics import median
from typing import Iterable, Sequence

from .schema import DayTrajectory

#: 建立基线所需的最少可信日
MIN_BASELINE_DAYS: int = 14

#: 单个指标至少要有这么多天有数据，才认为该指标可建模
MIN_SAMPLES_PER_METRIC: int = 5

#: 每个指标的尺度下限。含义：这种量在自然人身上不可能稳定到小于它。
SIGMA_FLOORS: dict[str, float] = {
    "wake_min": 10.0,        # 起床时刻，10 分钟
    "bed_min": 10.0,         # 就寝时刻，10 分钟
    "wakeups": 0.5,          # 起夜次数，半次
    "wakeup_min": 2.0,       # 起夜总时长，2 分钟
    "active_min": 30.0,      # 在家时长，30 分钟
    "longest_idle_min": 20.0,  # 白天最长无活动，20 分钟
    "room_min": 20.0,        # 单房间停留，20 分钟
}
DEFAULT_SIGMA_FLOOR: float = 5.0

#: 指标的人话名（报告/APP 用）
METRIC_LABELS: dict[str, str] = {
    "wake_min": "起床时间",
    "bed_min": "就寝时间",
    "wakeups": "起夜次数",
    "wakeup_min": "起夜总时长",
    "active_min": "在家时长",
    "longest_idle_min": "白天最长无活动",
}


def sigma_floor_for(metric: str) -> float:
    base = metric.split(":", 1)[0]
    return SIGMA_FLOORS.get(base, DEFAULT_SIGMA_FLOOR)


def metric_label(metric: str) -> str:
    if metric.startswith("room_min:"):
        return f"{metric.split(':', 1)[1]}停留时长"
    return METRIC_LABELS.get(metric, metric)


# ---------------------------------------------------------------- 稳健统计


@dataclass(slots=True)
class RobustStat:
    """一个指标的稳健基线。"""

    metric: str
    n: int
    median: float
    mad: float
    sigma_floor: float

    @property
    def sigma(self) -> float:
        """1.4826 × MAD。"""
        return 1.4826 * self.mad

    @property
    def effective_sigma(self) -> float:
        """实际用于算 z 的尺度：稳健 sigma 与业务下限取大。"""
        return max(self.sigma, self.sigma_floor)

    def z(self, x: float) -> float:
        """偏离度。|z| 越大越异常。"""
        return (x - self.median) / self.effective_sigma

    def ok_range(self, k: float = 2.0) -> tuple[float, float]:
        """容忍带：median ± k·sigma。"""
        s = self.effective_sigma
        return (self.median - k * s, self.median + k * s)

    def to_dict(self) -> dict:
        return {
            "metric": self.metric,
            "n": self.n,
            "median": round(self.median, 3),
            "mad": round(self.mad, 4),
            "sigma": round(self.sigma, 4),
            "effective_sigma": round(self.effective_sigma, 4),
            "sigma_floor": self.sigma_floor,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "RobustStat":
        return cls(
            metric=d["metric"],
            n=int(d["n"]),
            median=float(d["median"]),
            mad=float(d["mad"]),
            sigma_floor=float(d["sigma_floor"]),
        )


def robust_stat(metric: str, values: Sequence[float]) -> RobustStat:
    """从一组观测值算稳健基线。空输入抛 ValueError。"""
    if not values:
        raise ValueError(f"指标 {metric} 没有任何观测值")
    med = median(values)
    mad = median([abs(v - med) for v in values])
    return RobustStat(
        metric=metric, n=len(values), median=med, mad=mad, sigma_floor=sigma_floor_for(metric)
    )


# ---------------------------------------------------------------- 日指标抽取


def _minutes_since_midnight(dt) -> float:
    return dt.hour * 60 + dt.minute + dt.second / 60.0


def _longest_idle_min(t: DayTrajectory) -> float:
    """白天相邻活动段之间的最大空档。只有一段活动时为 0。"""
    sessions = sorted(t.sessions, key=lambda s: s.start)
    if len(sessions) < 2:
        return 0.0
    gaps = [
        (b.start - a.end).total_seconds() / 60.0 for a, b in zip(sessions, sessions[1:])
    ]
    return max(0.0, max(gaps))


def day_metrics(t: DayTrajectory, bedrooms: Iterable[str]) -> dict[str, float | None]:
    """从一天的轨迹抽出可建模的习惯量。

    返回 None 表示"这天没有这个量"（例如没配卧室就没有起床时间），
    该指标那一天不计入基线，也不会被当成 0。
    """
    beds = set(bedrooms)
    out: dict[str, float | None] = {
        "wake_min": None,
        "bed_min": None,
        "wakeups": None,
        "wakeup_min": None,
        "active_min": t.active_min,
        "longest_idle_min": _longest_idle_min(t),
    }

    if beds:
        ob = t.out_of_bed(beds)
        if ob is not None:
            out["wake_min"] = _minutes_since_midnight(ob)

        tb = t.to_bed(beds)
        if tb is not None:
            out["bed_min"] = _minutes_since_midnight(tb)

        wake = t.night_wakeups(beds)
        out["wakeups"] = float(len(wake))
        out["wakeup_min"] = sum(s.duration_min for s in wake)

    for room, sec in t.per_room_s.items():
        out[f"room_min:{room}"] = sec / 60.0

    return out


# ---------------------------------------------------------------- 基线


@dataclass(slots=True)
class HabitBaseline:
    """一个人的作息基线。"""

    tenant: str
    min_days: int
    bedrooms: list[str]
    rooms: list[str]
    days_used: list[str] = field(default_factory=list)
    days_skipped: list[str] = field(default_factory=list)
    days_outlier: list[str] = field(default_factory=list)
    days_exempt: list[str] = field(default_factory=list)
    metrics: dict[str, RobustStat] = field(default_factory=dict)
    created: str = ""
    version: str = "1"

    # -------------------------------------------------- 状态

    @property
    def n_days(self) -> int:
        return len(self.days_used)

    @property
    def ready(self) -> bool:
        """学够了没有。不够就不许判异常。"""
        return self.n_days >= self.min_days

    @property
    def remaining_days(self) -> int:
        return max(0, self.min_days - self.n_days)

    def progress_text(self) -> str:
        if self.ready:
            return f"已学习 {self.n_days} 天（门槛 {self.min_days} 天）"
        return f"学习进度 {self.n_days}/{self.min_days} 天，还差 {self.remaining_days} 天"

    def problems(self) -> list[str]:
        out: list[str] = []
        if not self.ready:
            out.append(f"{self.progress_text()}；学习期内不判异常")
        if self.days_skipped:
            out.append(
                f"{len(self.days_skipped)} 天数据不可信，未计入基线："
                + "、".join(self.days_skipped[:5])
                + ("…" if len(self.days_skipped) > 5 else "")
            )
        if self.days_outlier:
            out.append(
                f"{len(self.days_outlier)} 天已按「疑似异常日」剔除，避免把病倒学成正常："
                + "、".join(self.days_outlier)
            )
        if self.days_exempt:
            out.append(
                f"{len(self.days_exempt)} 天家属已确认（出门/住院等），未计入基线："
                + "、".join(self.days_exempt[:5])
            )
        if not self.bedrooms:
            out.append("未配置卧室，起床/就寝/起夜无法建模")
        missing = [m for m in ("wake_min", "bed_min") if m not in self.metrics]
        if self.bedrooms and missing:
            out.append(
                "以下指标样本不足未建模：" + "、".join(metric_label(m) for m in missing)
            )
        return out

    # -------------------------------------------------- 持久化

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "tenant": self.tenant,
            "created": self.created,
            "min_days": self.min_days,
            "ready": self.ready,
            "progress": self.progress_text(),
            "bedrooms": list(self.bedrooms),
            "rooms": list(self.rooms),
            "days_used": list(self.days_used),
            "days_skipped": list(self.days_skipped),
            "days_outlier": list(self.days_outlier),
            "days_exempt": list(self.days_exempt),
            "metrics": {k: v.to_dict() for k, v in sorted(self.metrics.items())},
            "problems": self.problems(),
        }

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return p

    @classmethod
    def from_dict(cls, d: dict) -> "HabitBaseline":
        return cls(
            tenant=d.get("tenant", ""),
            min_days=int(d.get("min_days", MIN_BASELINE_DAYS)),
            bedrooms=list(d.get("bedrooms", [])),
            rooms=list(d.get("rooms", [])),
            days_used=list(d.get("days_used", [])),
            days_skipped=list(d.get("days_skipped", [])),
            days_outlier=list(d.get("days_outlier", [])),
            days_exempt=list(d.get("days_exempt", [])),
            metrics={k: RobustStat.from_dict(v) for k, v in d.get("metrics", {}).items()},
            created=d.get("created", ""),
            version=d.get("version", "1"),
        )

    @classmethod
    def load(cls, path: str | Path) -> "HabitBaseline":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


#: 学习期内判定「疑似异常日」的偏离阈值
TRIM_Z: float = 3.0

#: 至少要在这么多个指标上同时偏离，才认定整天异常
#: （单指标一个尖峰很可能只是噪声，不足以剔掉一整天）
TRIM_MIN_SPIKES: int = 2

#: 一次最多剔除的比例
TRIM_MAX_FRACTION: float = 0.15


def _fit(
    per_day: dict[str, dict[str, float]], min_samples: int
) -> dict[str, RobustStat]:
    """把逐日指标拟合成稳健统计。样本不足的指标直接不建模。"""
    samples: dict[str, list[float]] = {}
    for m in per_day.values():
        for k, v in m.items():
            samples.setdefault(k, []).append(v)
    return {
        k: robust_stat(k, v) for k, v in samples.items() if len(v) >= min_samples
    }


def build_baseline(
    days: Sequence[DayTrajectory],
    bedrooms: Iterable[str] = (),
    *,
    tenant: str = "",
    min_days: int = MIN_BASELINE_DAYS,
    min_samples: int = MIN_SAMPLES_PER_METRIC,
    trim: bool = True,
    trim_z: float = TRIM_Z,
    exempt_days: Iterable[str] = (),
) -> HabitBaseline:
    """从多天轨迹建立习惯基线（两遍拟合）。

    第一遍：只用 ``is_reliable`` 的日子拟合。
    第二遍：找出「在 ≥2 个指标上偏离 > trim_z」的日子，当作疑似异常日剔除后重拟合。

    为什么需要第二遍：病倒那天**数据本身是可信的**（板子工作正常、覆盖率达标），
    只是人没动。它不会被第一道质量闸门挡住，却会把"病倒"写进基线。MAD 能
    抗住大部分，但三周里有三天病倒就抗不住了。

    ``exempt_days`` 是家属确认过的日子（出门/住院/来客）。它们**既不算可信日、
    也不算异常日**，直接不进基线——否则一次住院会把作息带歪一整轮。

    剔除有两道保护：不能剔到低于 ``min_samples``，也不能剔到低于 ``min_days``，
    单次最多剔 ``TRIM_MAX_FRACTION``。宁可少剔，不可把真实作息当异常扔掉。
    """
    beds = sorted(set(bedrooms))
    exempt = set(exempt_days)
    used: list[str] = []
    skipped: list[str] = []
    exempted: list[str] = []
    per_day: dict[str, dict[str, float]] = {}

    for t in days:
        key = t.day.isoformat()
        if key in exempt:
            exempted.append(key)
            continue
        if not t.is_reliable:
            skipped.append(key)
            continue
        used.append(key)
        per_day[key] = {
            k: float(v) for k, v in day_metrics(t, beds).items() if v is not None
        }

    stats = _fit(per_day, min_samples)
    outliers: list[str] = []

    if trim and len(per_day) > min_samples:
        candidates = [
            key
            for key, m in per_day.items()
            if sum(
                1 for k, v in m.items() if k in stats and abs(stats[k].z(v)) > trim_z
            )
            >= TRIM_MIN_SPIKES
        ]
        budget = min(
            len(candidates),
            max(0, len(per_day) - max(min_samples, min_days)),
            max(1, int(len(per_day) * TRIM_MAX_FRACTION)),
        )
        outliers = sorted(candidates)[:budget]
        if outliers:
            drop = set(outliers)
            for key in outliers:
                per_day.pop(key, None)
            used = [u for u in used if u not in drop]
            stats = _fit(per_day, min_samples)

    rooms = sorted(
        {m.split(":", 1)[1] for m in stats if m.startswith("room_min:")}
    )

    return HabitBaseline(
        tenant=tenant,
        min_days=min_days,
        bedrooms=beds,
        rooms=rooms,
        days_used=sorted(used),
        days_skipped=sorted(skipped),
        days_outlier=outliers,
        days_exempt=sorted(exempted),
        metrics=stats,
        created=datetime.now().isoformat(timespec="seconds"),
    )


def baseline_for_person(
    days: Sequence[DayTrajectory],
    bedrooms: Iterable[str] = (),
    *,
    tenant: str = "",
    min_days: int = MIN_BASELINE_DAYS,
) -> tuple[HabitBaseline, dict]:
    """建基线并返回一份可直接塞进 JSON 的摘要。"""
    b = build_baseline(days, bedrooms, tenant=tenant, min_days=min_days)
    summary = {
        "tenant": b.tenant,
        "ready": b.ready,
        "progress": b.progress_text(),
        "n_days": b.n_days,
        "min_days": b.min_days,
        "metrics": {k: v.to_dict() for k, v in sorted(b.metrics.items())},
        "problems": b.problems(),
    }
    return b, summary
