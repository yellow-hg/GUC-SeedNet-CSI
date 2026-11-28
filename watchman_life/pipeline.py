"""L1→L3：观测分类、数据质量、轨迹重建。

顺序：Observations → (per-room DataQuality + RoomSessions) → Transitions → DayTrajectory

两条容易写错的地方，这里显式处理：

* **unknown 不是 absent**。它既不算有人也不算无人，在 session 里表现为"洞"，
  在质量里表现为覆盖率损失。全模块只有 :func:`classify_ratio` 能产生三态。
* **质量按房间算**。每间屋一块 RX 板；一块板掉线时其它板照常出数，
  所以"相邻观测间隔"这一全局指标完全看不出问题。必须逐房间计量，
  再取最差的一间作为当天的可信度。
"""

from __future__ import annotations

from datetime import date
from typing import Iterable, Sequence

from .schema import (
    BRIDGE_GAP_S,
    GAP_S,
    RATIO_PRESENT_HI,
    RATIO_PRESENT_LO,
    WAKE_MIN_S,
    WINDOW_S,
    DataQuality,
    DayTrajectory,
    Observation,
    RoomSession,
    State,
    Transition,
    is_night,
)

__all__ = [
    "build_day",
    "build_quality",
    "build_sessions",
    "build_transitions",
    "classify_observation",
    "classify_ratio",
    "default_bedrooms",
    "is_bedroom",
    "is_night",
    "summarize",
]

#: 卧室房间名关键词
BEDROOM_KEYWORDS = ("卧", "床", "睡")


def is_bedroom(name: str) -> bool:
    return any(k in name for k in BEDROOM_KEYWORDS)


def default_bedrooms(rooms: Iterable[str]) -> set[str]:
    return {r for r in rooms if is_bedroom(r)}


# ---------------------------------------------------------------- L1：分类


def classify_ratio(
    ratio: float | None,
    *,
    stream_ok: bool = True,
    lo: float = RATIO_PRESENT_LO,
    hi: float = RATIO_PRESENT_HI,
) -> State:
    """幅度比 → 三态。

    这是**唯一**允许产生 ``absent`` 的地方。``stream_ok=False`` 时无条件
    返回 ``unknown``——不允许存在"因为没数据所以判定没人"的代码路径。
    """
    if not stream_ok:
        return "unknown"
    if ratio is None or ratio <= 0:
        return "unknown"
    if ratio < lo or ratio > hi:
        return "present"
    return "absent"


def classify_observation(
    ts,
    room: str,
    ratio: float | None,
    *,
    stream_ok: bool = True,
    conf: float | None = None,
) -> Observation:
    """构造一条 L1 观测。状态只由 :func:`classify_ratio` 决定。"""
    return Observation(
        ts=ts,
        room=room,
        state=classify_ratio(ratio, stream_ok=stream_ok),
        ratio=ratio,
        conf=conf,
        stream_ok=stream_ok,
    )


# ---------------------------------------------------------------- 数据质量


def build_quality(observations: Sequence[Observation], room: str | None = None) -> DataQuality:
    """统计**一个房间**的覆盖率与断流。

    断流 = 相邻两个窗之间的空白超过 ``GAP_S``。这段时间传感器根本没出数，
    其间应当视为 unknown，而不是"没人"。
    """
    obs = observations
    if room is not None:
        obs = [o for o in obs if o.room == room]
    obs = sorted(obs, key=lambda o: o.ts)

    q = DataQuality(room=room or "")
    if not obs:
        return q

    q.first_ts = obs[0].ts
    q.last_ts = obs[-1].ts
    q.n_observations = len(obs)
    q.n_ok = sum(1 for o in obs if o.stream_ok)
    q.n_unknown = sum(1 for o in obs if o.state == "unknown")

    for prev, cur in zip(obs, obs[1:]):
        dt = (cur.ts - prev.ts).total_seconds()
        uncovered = dt - WINDOW_S
        if uncovered > GAP_S:
            q.dead_s += uncovered
            q.n_blackouts += 1
            q.longest_blackout_s = max(q.longest_blackout_s, uncovered)

    return q


def _merge_quality(per_room: dict[str, DataQuality]) -> DataQuality:
    """多房间 → 当天汇总。空白取最差房间，断流次数求和。"""
    if not per_room:
        return DataQuality()

    qs = list(per_room.values())
    firsts = [q.first_ts for q in qs if q.first_ts]
    lasts = [q.last_ts for q in qs if q.last_ts]

    g = DataQuality(
        room="",
        first_ts=min(firsts) if firsts else None,
        last_ts=max(lasts) if lasts else None,
        n_observations=sum(q.n_observations for q in qs),
        n_ok=sum(q.n_ok for q in qs),
        n_unknown=sum(q.n_unknown for q in qs),
        # 空白取最差房间：宁可整体报"看不见"，也不平均掉某个盲区
        dead_s=max(q.dead_s for q in qs),
        n_blackouts=sum(q.n_blackouts for q in qs),
        longest_blackout_s=max(q.longest_blackout_s for q in qs),
    )
    return g


# ---------------------------------------------------------------- L3：轨迹


def build_sessions(
    observations: Iterable[Observation],
    *,
    bridge_gap_s: float = BRIDGE_GAP_S,
) -> list[RoomSession]:
    """把每个房间的 present 窗合并成 session。

    迟滞规则：相邻两个 present 窗间隔 <= ``bridge_gap_s`` 就归入同一段，
    中间夹的 absent/unknown 窗记为洞但不切断——避免"人一直坐在那，
    幅度偶尔回到空场区间"被切成几十段。
    """
    by_room: dict[str, list[Observation]] = {}
    for o in observations:
        if o.is_present:
            by_room.setdefault(o.room, []).append(o)

    sessions: list[RoomSession] = []
    for room, obs in by_room.items():
        obs.sort(key=lambda o: o.ts)
        cur: list[Observation] = [obs[0]]
        for prev, cur_o in zip(obs, obs[1:]):
            if (cur_o.ts - prev.ts).total_seconds() <= bridge_gap_s:
                cur.append(cur_o)
            else:
                sessions.append(_to_session(room, cur))
                cur = [cur_o]
        sessions.append(_to_session(room, cur))

    sessions.sort(key=lambda s: s.start)
    return sessions


def _to_session(room: str, obs: list[Observation]) -> RoomSession:
    confs = [o.conf for o in obs if o.conf is not None]
    return RoomSession(
        room=room,
        start=obs[0].ts,
        end=obs[-1].ts,
        n_windows=len(obs),
        mean_conf=(sum(confs) / len(confs)) if confs else 0.0,
    )


def build_transitions(sessions: Sequence[RoomSession]) -> list[Transition]:
    """房间转移。只认"确实换了房间"，同房间相邻段不算。"""
    ordered = sorted(sessions, key=lambda s: s.start)
    out: list[Transition] = []
    for a, b in zip(ordered, ordered[1:]):
        if a.room == b.room:
            continue
        out.append(
            Transition(
                ts=b.start,
                from_room=a.room,
                to_room=b.room,
                gap_s=max(0.0, (b.start - a.end).total_seconds()),
            )
        )
    return out


def build_day(
    observations: Sequence[Observation],
    day: date,
    *,
    expected_rooms: Sequence[str] = (),
) -> DayTrajectory:
    """一天的全部观测 → 日轨迹。

    ``expected_rooms`` 是设备台账里"本应在线"的房间。缺失的房间会被补一条
    零观测的质量记录——**整块板掉线的房间不能从统计里静静消失**，
    否则覆盖率会显示 100%，而实际上有一间屋根本没看。
    """
    todays = [o for o in observations if o.ts.date() == day]
    seen = {o.room for o in todays}
    rooms = sorted(seen | {r for r in expected_rooms})

    room_quality = {r: build_quality(todays, r) for r in rooms}
    sessions = build_sessions(todays)
    transitions = build_transitions(sessions)

    per_room: dict[str, float] = {}
    for s in sessions:
        per_room[s.room] = per_room.get(s.room, 0.0) + s.duration_s

    return DayTrajectory(
        day=day,
        sessions=sessions,
        transitions=transitions,
        quality=_merge_quality(room_quality),
        room_quality=room_quality,
        per_room_s=per_room,
    )


# ---------------------------------------------------------------- 汇总


def summarize(t: DayTrajectory, bedrooms: set[str] | None = None) -> dict:
    """给 API / JSON 用的扁平摘要。字段名即接口契约。"""
    bedrooms = set(bedrooms or ())
    q = t.quality
    wake = t.night_wakeups(bedrooms) if bedrooms else []
    return {
        "day": t.day.isoformat(),
        "reliable": t.is_reliable,
        "coverage": round(t.coverage, 4),
        "span_hours": round(q.span_s / 3600.0, 2),
        "problems": t.problems(),
        "bedrooms": sorted(bedrooms),
        "out_of_bed": (t.out_of_bed(bedrooms).isoformat() if bedrooms and t.out_of_bed(bedrooms) else None),
        "to_bed": (t.to_bed(bedrooms).isoformat() if bedrooms and t.to_bed(bedrooms) else None),
        "last_presence": t.last_presence.isoformat() if t.last_presence else None,
        "active_minutes": round(t.active_min, 1),
        "active_ratio": round(t.active_ratio, 4),
        "per_room_minutes": {k: round(v / 60.0, 1) for k, v in sorted(t.per_room_s.items())},
        "room_quality": {
            name: {
                "coverage": round(rq.coverage, 4),
                "blackouts": rq.n_blackouts,
                "longest_blackout_s": round(rq.longest_blackout_s, 1),
                "n_observations": rq.n_observations,
            }
            for name, rq in sorted(t.room_quality.items())
        },
        "n_sessions": len(t.sessions),
        "n_transitions": len(t.transitions),
        "night_wakeups": [
            {"room": s.room, "start": s.start.isoformat(), "minutes": round(s.duration_min, 1)}
            for s in wake
        ],
    }
