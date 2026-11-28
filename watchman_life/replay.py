"""回放器：把"一天的信号"喂进事件层。

两个来源：

* :func:`synthetic_day` —— 合成一份作息规整的一天。用于**验证管线本身**：
  报告出得来、起床时刻对得上、断流被识别、夜间起夜被数出来。
  它是测试夹具，不是证据，输出必须显式标注来源。
* :func:`from_chain_db` —— 兼容导入 ``chain.db`` 的历史 ``sense`` 事件。

关于 chain.db 的诚实说明：它的 ``sense`` payload **只有**
``{activity, conf}``，不存 presence。所以这里只能做代理重建：
``无人`` → absent，``不确定`` → unknown，其余 → present。
代理不是真相，导入时会把代理的质量单独统计出来一并返回。
"""

from __future__ import annotations

import json
import random
import sqlite3
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Iterable, Sequence

from .pipeline import classify_observation, default_bedrooms, is_bedroom
from .schema import WINDOW_S, Observation

#: 活动类别里代表"无人"与"拒识"的字面值（与 csi_firmware 的 UNIFIED_CN 一致）
LABEL_ABSENT = "无人"
LABEL_ABSTAIN = "不确定"

#: 合成日默认的房间集合
DEFAULT_ROOMS = ("主卧", "客厅", "卫生间")


# ---------------------------------------------------------------- 合成日


@dataclass(frozen=True, slots=True)
class Segment:
    """作息表里的一段：[start, end) 待在这个房间。"""

    start: str  # "HH:MM"
    end: str
    room: str

    def to_times(self, day: date) -> tuple[datetime, datetime]:
        def _t(s: str) -> datetime:
            h, m = s.split(":")
            hi, mi = int(h), int(m)
            # "24:00" 是当日结束的写法，不是合法 time
            if hi >= 24:
                return datetime.combine(day, time(0, 0)) + timedelta(days=1)
            return datetime.combine(day, time(hi, mi))

        return _t(self.start), _t(self.end)


#: 白天各段落的结束位置，按「起床到就寝」总时长的比例给。
#: 用比例而不是固定分钟数：起床/就寝一旦抖动，固定分钟数会放不下
#: （曾因此直接抛错），比例分配则自动压缩/拉伸，形状保持合理。
_DAY_LAYOUT: tuple[tuple[float, str], ...] = (
    (8 / 930, "卫生间"),
    (15 / 930, "主卧"),
    (90 / 930, "客厅"),
    (100 / 930, "卫生间"),
    (320 / 930, "客厅"),
    (342 / 930, "卫生间"),
    (380 / 930, "客厅"),
    (460 / 930, "主卧"),   # 午休
    (470 / 930, "卫生间"),
    (680 / 930, "客厅"),
    (696 / 930, "卫生间"),
    (920 / 930, "客厅"),
    (1.0, "卫生间"),       # 就寝前最后一次卫生间
)

#: 白天时长（起床→就寝）的合理区间，分钟
MIN_DAY_SPAN: int = 600
MAX_DAY_SPAN: int = 1080


def _hm(minutes: int) -> str:
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def make_schedule(wake_min: int, bed_min: int) -> tuple[Segment, ...]:
    """按起床/就寝时刻生成一天作息表。

    夜里 02:30 固定起夜一次；白天按 ``_DAY_LAYOUT`` 的比例切分。
    参数不合理时抛 ``ValueError``——宁可报错，也不要生成一张时间倒流的作息表。
    """
    if wake_min < 158:
        raise ValueError("wake_min 必须晚于 02:38（夜间起夜段结束）")
    if bed_min >= 1440:
        raise ValueError("bed_min 必须早于 24:00")
    span = bed_min - wake_min
    if not (MIN_DAY_SPAN <= span <= MAX_DAY_SPAN):
        raise ValueError(
            f"起床到就寝只有 {span} 分钟，超出合理区间 [{MIN_DAY_SPAN}, {MAX_DAY_SPAN}]"
        )

    segs: list[Segment] = [
        Segment("00:00", "02:30", "主卧"),
        Segment("02:30", "02:38", "卫生间"),
        Segment("02:38", _hm(wake_min), "主卧"),
    ]

    prev = wake_min
    for frac, room in _DAY_LAYOUT:
        end = bed_min if frac >= 1.0 else wake_min + round(frac * span)
        end = max(end, prev + 1)  # 保证严格递增，不产出零长度段
        segs.append(Segment(_hm(prev), _hm(end), room))
        prev = end

    if prev < 1440:
        segs.append(Segment(_hm(prev), "24:00", "主卧"))
    return tuple(segs)


def make_sick_schedule(bedroom: str = "主卧") -> tuple[Segment, ...]:
    """病倒的一天：整天待在卧室，没离开过床。

    这是"没起床"在信号上的真实形态——**不是"没人"，是"有人但没动"**。
    能不能识别它，正是习惯学习的核心能力。
    """
    return (Segment("00:00", "24:00", bedroom),)


#: 一位独居老人的典型一天。夜里睡在主卧，02:30 起夜一次，06:10 起床。
DEFAULT_SCHEDULE: tuple[Segment, ...] = make_schedule(370, 1300)

_RATIO_PRESENT = 0.62   # 遮挡主导
_RATIO_ABSENT = 1.00    # 空场


def synthetic_day(
    day: date,
    *,
    rooms: Sequence[str] = DEFAULT_ROOMS,
    schedule: Sequence[Segment] = DEFAULT_SCHEDULE,
    fps: float = 0.4,
    seed: int = 0,
    flicker: float = 0.02,
    blackout: tuple[str, str, str] | None = ("客厅", "15:00", "15:15"),
) -> list[Observation]:
    """合成一天的观测流。

    ``flicker``：有人房间偶尔被误判成无人的比例（测迟滞是否生效）。
    ``blackout``：(房间, 起, 止)。这段时间该房间**完全没有窗**，
    模拟串口掉线 / 板子重启——不是"判定无人"。
    """
    rng = random.Random(seed)
    step = 1.0 / fps
    n_ticks = int(86400 / step)

    spans = [(seg.to_times(day), seg.room) for seg in schedule]

    dead: dict[str, tuple[datetime, datetime]] = {}
    if blackout:
        dead_room, b0, b1 = blackout
        dead[dead_room] = Segment(b0, b1, dead_room).to_times(day)

    out: list[Observation] = []
    for i in range(n_ticks):
        ts = datetime.combine(day, time()) + timedelta(seconds=i * step)
        active: str | None = None
        for (t0, t1), room in spans:
            if t0 <= ts < t1:
                active = room
                break

        for room in rooms:
            # 断流：该房间这一拍根本没有窗（与"判定无人"是两回事）
            if room in dead and dead[room][0] <= ts < dead[room][1]:
                continue

            if room == active:
                # 偶发漏检，测试 session 迟滞
                ratio = _RATIO_ABSENT if rng.random() < flicker else _RATIO_PRESENT
            else:
                ratio = _RATIO_ABSENT

            # state 一律由闸门产生，不在生成端写死
            out.append(classify_observation(ts, room, ratio, stream_ok=True, conf=0.9))

    return out


# ---------------------------------------------------------------- 多日序列


def _jitter(rng: random.Random, center: int, half: int) -> int:
    return center + rng.randint(-half, half)


def _iter_series(
    start: date,
    n_days: int,
    *,
    seed: int = 0,
    wake: tuple[int, int] = (370, 15),
    bed: tuple[int, int] = (1300, 20),
    sick_days: Sequence[int] = (),
    rooms: Sequence[str] = DEFAULT_ROOMS,
    blackout: tuple[str, str, str] | None = ("客厅", "15:00", "15:15"),
    fps: float = 0.1,
):
    """逐日产出 (日期, 观测流)。每天用完即可丢弃，不攒在内存里。"""
    rng = random.Random(seed)
    sick = set(sick_days)
    for i in range(n_days):
        d = start + timedelta(days=i)
        if i in sick:
            sched = make_sick_schedule()
        else:
            sched = make_schedule(_jitter(rng, *wake), _jitter(rng, *bed))
        yield d, synthetic_day(
            d,
            rooms=rooms,
            schedule=sched,
            fps=fps,
            seed=rng.randrange(1 << 30),
            blackout=blackout,
        )


def synthetic_series(
    start: date,
    n_days: int,
    *,
    seed: int = 0,
    wake: tuple[int, int] = (370, 15),
    bed: tuple[int, int] = (1300, 20),
    sick_days: Sequence[int] = (),
    rooms: Sequence[str] = DEFAULT_ROOMS,
    blackout: tuple[str, str, str] | None = ("客厅", "15:00", "15:15"),
    fps: float = 0.1,
) -> dict[date, list[Observation]]:
    """生成连续多天的观测流。

    每天在 ``wake`` / ``bed`` 给定的中心时刻附近抖动 ``±half`` 分钟，
    模拟真实作息的自然波动；``sick_days`` 里的日子换成"整天没起床"。

    默认 ``fps=0.1``（10 秒一窗）——比单日的 0.4fps 稀，但仍满足
    ``到点间隔 - 窗长 <= GAP_S``，不会误判成断流，同时把 20 天的内存
    开销压到可接受范围。
    """
    return dict(
        _iter_series(
            start,
            n_days,
            seed=seed,
            wake=wake,
            bed=bed,
            sick_days=sick_days,
            rooms=rooms,
            blackout=blackout,
            fps=fps,
        )
    )


def synthetic_trajectories(
    start: date,
    n_days: int,
    *,
    expected_rooms: Sequence[str] = DEFAULT_ROOMS,
    **kwargs,
):
    """生成多天并直接建成 ``DayTrajectory``，逐日释放观测流。"""
    from .pipeline import build_day

    out = []
    for d, obs in _iter_series(start, n_days, rooms=expected_rooms, **kwargs):
        out.append(build_day(obs, d, expected_rooms=expected_rooms))
    return out


# ---------------------------------------------------------------- chain 导入


@dataclass(slots=True)
class ChainImport:
    """代理重建的结果，连同"这份代理有多可信"一起返回。"""

    observations: list[Observation]
    n_total: int = 0
    n_absent: int = 0
    n_abstain: int = 0
    n_present: int = 0
    days: list[str] = None  # type: ignore[assignment]
    rooms: list[str] = None  # type: ignore[assignment]
    note: str = ""

    @property
    def abstain_ratio(self) -> float:
        return self.n_abstain / self.n_total if self.n_total else 0.0


def from_chain_db(
    db_path: str | Path,
    *,
    room: str = "主卧",
    day: str | None = None,
) -> ChainImport:
    """从 ``chain.db`` 的 ``sense`` 事件代理重建观测流。

    只读、不修改数据库。``room`` 是这串事件所属的房间名——chain 里不存房间，
    所以必须由调用方声明。
    """
    path = Path(db_path)
    if not path.exists():
        raise FileNotFoundError(f"找不到 chain.db：{path}")

    where = "kind='sense'"
    params: tuple = ()
    if day:
        where += " AND substr(ts,1,10)=?"
        params = (day,)

    rows: list[tuple[str, str]] = []
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as conn:
        cur = conn.cursor()
        cur.execute(f"select ts, payload from events where {where} order by ts", params)
        rows = cur.fetchall()

    res = ChainImport(observations=[], n_total=len(rows))
    if not rows:
        res.days, res.rooms = [], [room]
        res.note = "该时间范围内没有 sense 事件"
        return res

    days: set[str] = set()
    for ts_s, payload in rows:
        try:
            d = json.loads(payload)
        except json.JSONDecodeError:
            res.n_abstain += 1
            continue
        label = d.get("activity") or LABEL_ABSTAIN
        conf = d.get("conf")
        ts = datetime.fromisoformat(ts_s)
        days.add(ts_s[:10])

        # 代理映射：只有明确"无人"才敢说无人；拒识一律 unknown
        if label == LABEL_ABSENT:
            ratio: float | None = 1.00
            res.n_absent += 1
        elif label == LABEL_ABSTAIN:
            ratio = None
            res.n_abstain += 1
        else:
            ratio = 0.62
            res.n_present += 1

        res.observations.append(
            classify_observation(ts, room, ratio, stream_ok=ratio is not None, conf=conf)
        )

    res.days = sorted(days)
    res.rooms = [room]
    res.note = (
        "chain.db 的 sense 事件不存 presence，本流为代理重建："
        f"无人={res.n_absent}、不确定={res.n_abstain}、其余={res.n_present}。"
        "代理不等于真相，报告需标注来源。"
    )
    return res
