"""守望生活层 · 数据契约。

M0 的四条红线，后续所有模块都不得违反：

1. **三态**。任何时刻的结论只有 ``present`` / ``absent`` / ``unknown`` 三种。
   设备断流、幅度失稳、标定缺失一律落 ``unknown``，**绝不落** ``absent``。
   原因：presence 现在是幅度比硬闸门（``ratio < 0.88 or ratio > 1.12``），
   CSI 流一断 ratio 就失真，若按 ``absent`` 输出，习惯引擎会把"传感器坏了"
   读成"今天 6 点没起床"，半夜给家属打电话。这是这类产品的头号死因。

2. **房间是一等字段**。轨迹 = 房间级序列（几点在哪个房间、待多久），
   不是室内坐标。单链路 (1Tx→1Rx) 物理解不出位置，不承诺。

3. **质量按房间独立计量**。每间屋一块 RX 板，一块板掉线时，
   其它板还在正常出数——所以全局的"相邻观测间隔"看不出来。
   覆盖率必须逐房间算，取最差的那间作为当天的可信度。

4. **作息靠房间转移，不靠"第一次有人"**。夜里睡在卧室，传感器会持续判
   "有人"，所以"第一次有人"是 00:00 而不是 6:00。起床 = 第一次离开卧室，
   起夜 = 夜间离开卧室且停留足够久。写错这条，整份作息基线都是废的。

纯标准库实现（无 numpy/torch），因为目标是树莓派本地全离线。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Literal, Optional

# ---------------------------------------------------------------- 三态与阈值

State = Literal["present", "absent", "unknown"]

#: 一个 CSI 窗 2 秒（200 帧 @100Hz）
WINDOW_S: float = 2.0

#: 幅度比闸门。ratio 落在 [LO, HI] 内判"无人体扰动"。
#: 与 csi_firmware/tools/config.py 的 PRESENCE_RATIO=0.88 保持一致：
#: 遮挡主导 → 幅度下降；反射主导 → 幅度上升。两个方向都算有人。
RATIO_PRESENT_LO: float = 0.88
RATIO_PRESENT_HI: float = 1.12

#: 超过这么久没有窗 → 断流，其间 unknown
GAP_S: float = 15.0

#: 相邻两个 present 窗间隔小于此值 → 归入同一段有人（迟滞，抗抖动）
BRIDGE_GAP_S: float = 30.0

#: 日覆盖率下限。低于此值不出结论、不入基线。
MIN_COVERAGE: float = 0.60

#: 作息窗覆盖：首个观测须早于此小时、末个观测须晚于此小时
ROUTINE_START_BEFORE_H: int = 6
ROUTINE_END_AFTER_H: int = 20

#: 夜间时段 [NIGHT_START_H, NIGHT_END_H)，用于识别起夜
NIGHT_START_H: int = 0
NIGHT_END_H: int = 5

#: 夜间离开卧室后停留超过这么久，才算一次起夜（否则是路过/误检）
WAKE_MIN_S: float = 300.0

#: "起床"只在这个小时之后才认
DAY_START_H: int = 4

SECONDS_PER_DAY: float = 86400.0


def is_night(ts: datetime) -> bool:
    return NIGHT_START_H <= ts.hour < NIGHT_END_H


# ---------------------------------------------------------------- 观测


@dataclass(slots=True)
class Observation:
    """L1 输出。一个 CSI 窗对应一条。"""

    ts: datetime
    room: str
    state: State
    ratio: Optional[float] = None
    conf: Optional[float] = None
    #: CSI 流是否健康（有窗、幅度未失稳、标定在位）。False → state 必为 unknown
    stream_ok: bool = True

    @property
    def is_present(self) -> bool:
        return self.state == "present"


@dataclass(slots=True)
class RoomSession:
    """一段连续的"有人"。"""

    room: str
    start: datetime
    end: datetime
    n_windows: int = 0
    mean_conf: float = 0.0

    @property
    def duration_s(self) -> float:
        return (self.end - self.start).total_seconds()

    @property
    def duration_min(self) -> float:
        return self.duration_s / 60.0


@dataclass(slots=True)
class Transition:
    """房间转移。``from_room`` / ``to_room`` 为 None 表示进出观测范围。"""

    ts: datetime
    from_room: Optional[str]
    to_room: Optional[str]
    gap_s: float = 0.0


# ---------------------------------------------------------------- 数据质量


@dataclass(slots=True)
class DataQuality:
    """**单个房间**的观测质量。不能拿它单独代表整天。"""

    room: str = ""
    first_ts: Optional[datetime] = None
    last_ts: Optional[datetime] = None
    n_observations: int = 0
    n_ok: int = 0
    n_unknown: int = 0
    dead_s: float = 0.0
    n_blackouts: int = 0
    longest_blackout_s: float = 0.0

    @property
    def span_s(self) -> float:
        if not self.first_ts or not self.last_ts:
            return 0.0
        return (self.last_ts - self.first_ts).total_seconds() + WINDOW_S

    @property
    def coverage(self) -> float:
        """本房间：观测跨度内健康流所占比例。与采样率无关。"""
        span = self.span_s
        if span <= 0:
            return 0.0
        return max(0.0, min(1.0, 1.0 - self.dead_s / span))

    @property
    def covers_routine_window(self) -> bool:
        if not self.first_ts or not self.last_ts:
            return False
        return (
            self.first_ts.hour < ROUTINE_START_BEFORE_H
            and self.last_ts.hour >= ROUTINE_END_AFTER_H
        )


# ---------------------------------------------------------------- 日轨迹


@dataclass(slots=True)
class DayTrajectory:
    """L3 日轨迹。报告与习惯基线的唯一输入。"""

    day: date
    sessions: list[RoomSession] = field(default_factory=list)
    transitions: list[Transition] = field(default_factory=list)
    #: 整天汇总（观测时段、点数、断流合计）
    quality: DataQuality = field(default_factory=DataQuality)
    #: 每房间独立质量——可信度由最差的那间决定
    room_quality: dict[str, DataQuality] = field(default_factory=dict)
    per_room_s: dict[str, float] = field(default_factory=dict)

    # -------------------------------------------------- 可信度（取最差房间）

    @property
    def coverage(self) -> float:
        if not self.room_quality:
            return self.quality.coverage
        return min(q.coverage for q in self.room_quality.values())

    @property
    def worst_room(self) -> Optional[tuple[str, DataQuality]]:
        if not self.room_quality:
            return None
        name, q = min(self.room_quality.items(), key=lambda kv: kv[1].coverage)
        return name, q

    @property
    def is_reliable(self) -> bool:
        """当天能不能出结论、能不能进习惯基线。"""
        if self.quality.n_observations == 0:
            return False
        if not self.quality.covers_routine_window:
            return False
        return self.coverage >= MIN_COVERAGE

    def problems(self) -> list[str]:
        """人话描述数据问题，直接进报告抬头。"""
        q = self.quality
        out: list[str] = []
        if q.n_observations == 0:
            return ["本日没有任何观测数据"]
        if not q.first_ts:
            return ["观测时间缺失"]
        if not q.covers_routine_window:
            out.append(
                f"观测只覆盖 {q.first_ts:%H:%M}–{q.last_ts:%H:%M}，"
                "未覆盖完整作息窗（需 06:00 前开始、20:00 后结束）"
            )
        # 逐房间点名，尤其"整间屋没数据"——它不会自己消失，必须被看见
        for name, rq in sorted(self.room_quality.items(), key=lambda kv: kv[1].coverage):
            if rq.n_observations == 0:
                out.append(f"「{name}」全天没有数据（板子离线或未接入）")
            elif rq.coverage < MIN_COVERAGE:
                out.append(
                    f"「{name}」数据覆盖率仅 {rq.coverage:.0%}"
                    f"（下限 {MIN_COVERAGE:.0%}），断流 {rq.n_blackouts} 次"
                )
        return out

    # -------------------------------------------------- 派生指标

    @property
    def first_presence(self) -> Optional[datetime]:
        """当天第一个"白天时段"的有人段起点。仅作参考，**不是起床时间**。"""
        for s in sorted(self.sessions, key=lambda x: x.start):
            if s.start.hour >= DAY_START_H:
                return s.start
        return None

    @property
    def last_presence(self) -> Optional[datetime]:
        """末次活动（就寝 / 离家的代理量）。"""
        if not self.sessions:
            return None
        return max(s.end for s in self.sessions)

    @property
    def active_s(self) -> float:
        """有人总时长 = 各房间有人时段的**并集**。

        不能把各房间 session 直接相加：两块板同时判"有人"时（邻居走动、
        多径串扰）会把同一段时间数两遍，"在家时长"就会被夸大。
        """
        if not self.sessions:
            return 0.0
        ivs = sorted((s.start, s.end) for s in self.sessions)
        total = 0.0
        cur_s, cur_e = ivs[0]
        for s, e in ivs[1:]:
            if s <= cur_e:
                cur_e = max(cur_e, e)
            else:
                total += (cur_e - cur_s).total_seconds()
                cur_s, cur_e = s, e
        total += (cur_e - cur_s).total_seconds()
        return total

    @property
    def active_min(self) -> float:
        return self.active_s / 60.0

    @property
    def active_ratio(self) -> float:
        """有人时长 / 观测跨度。注意分母是 span 而非 24h。"""
        span = self.quality.span_s
        return self.active_s / span if span > 0 else 0.0

    def in_room_s(self, room: str) -> float:
        """单个房间的停留时长（同房间相邻段已合并，无需再去重）。"""
        return self.per_room_s.get(room, 0.0)

    @property
    def rooms(self) -> list[str]:
        return sorted(self.per_room_s)

    # -------------------------------------------------- 作息

    def out_of_bed(self, bedrooms: set[str]) -> Optional[datetime]:
        """起床时刻 = 当天第一次「卧室 → 非卧室」转移（不早于 DAY_START_H）。"""
        for tr in self._sorted_transitions():
            if (
                tr.from_room in bedrooms
                and tr.to_room not in bedrooms
                and tr.ts.hour >= DAY_START_H
            ):
                return tr.ts
        return None

    def to_bed(self, bedrooms: set[str]) -> Optional[datetime]:
        """就寝时刻 = 当天最后一次「非卧室 → 卧室」转移。"""
        last: Optional[datetime] = None
        for tr in self._sorted_transitions():
            if tr.from_room not in bedrooms and tr.to_room in bedrooms:
                last = tr.ts
        return last

    def night_wakeups(self, bedrooms: set[str]) -> list[RoomSession]:
        """夜间起夜。

        定义：夜间从卧室离开，且在目的房间停留 >= ``WAKE_MIN_S``。
        **不是**"夜间所有有人段"——整夜睡在卧室也是一段"有人"，
        按后者的口径会把睡觉数成起夜。

        未配置卧室（单房间部署）时无法判断起夜：同房间内离床仍是"有人"，
        这里返回空表，报告需显式说明"无法判断"。
        """
        if not bedrooms:
            return []
        out: list[RoomSession] = []
        for tr in self._sorted_transitions():
            if not is_night(tr.ts):
                continue
            if not (tr.from_room in bedrooms and tr.to_room not in bedrooms):
                continue
            dest = min(
                (s for s in self.sessions if s.room == tr.to_room and s.start >= tr.ts),
                key=lambda s: s.start,
                default=None,
            )
            if dest is not None and dest.duration_s >= WAKE_MIN_S:
                out.append(dest)
        return out

    def bedtime_gap_min(self) -> Optional[float]:
        """末次活动到观测结束的空白时长——"入睡/离家/断流"三者的共同表象。"""
        if not self.sessions or not self.quality.last_ts:
            return None
        gap = (self.quality.last_ts - self.last_presence).total_seconds()
        return gap / 60.0

    def _sorted_transitions(self) -> list[Transition]:
        return sorted(self.transitions, key=lambda x: x.ts)

    def timeline(self) -> str:
        """一天的压缩轨迹：主卧[06:10-07:20] → 卫生间[07:22-07:31] → …"""
        if not self.sessions:
            return "（无活动记录）"
        return " → ".join(
            f"{s.room}[{s.start:%H:%M}-{s.end:%H:%M}]"
            for s in sorted(self.sessions, key=lambda x: x.start)
        )
