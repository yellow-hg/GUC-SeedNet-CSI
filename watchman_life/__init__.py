"""守望生活层（watchman_life）。

把「有人 / 无人」的时间序列，变成家属看得懂的每日活动报告。

分层：

    L1 闸门   check_stream      这条流值不值得信（到点率/卡死/越界）
    L1 感知   classify_ratio    幅度比 → present / absent / unknown
    L1 校准   calibrate_empty   25 秒空场 → 这间屋的判定区间
    L2 事件   Observation       带房间、心跳、置信的结构化观测
    L3 轨迹   build_day         有人段、房间转移、日统计、数据质量
    L4 习惯   build_baseline    中位数 + MAD 稳健基线，14 天门槛
    L5 异常   assess            分级判定（观察/提醒/上报 + 急症）
    L6 呈现   render            日报告；build_payload → PWA 状态包
    ----      replay            合成日/多日序列 / chain.db 代理重建

设计红线见 :mod:`watchman_life.schema`，最简单的记法：
**没数据 ≠ 没人**。
"""

from .anomaly import (
    CAPABILITY_NOTE,
    EXEMPT_REASONS,
    DayAssessment,
    Exemption,
    Finding,
    add_exemption,
    assess,
    assess_series,
    find_exemption,
    load_exemptions,
    longest_absence_s,
    render_assessment,
    save_exemptions,
)
from .baseline import (
    HabitBaseline,
    RobustStat,
    build_baseline,
    day_metrics,
    metric_label,
    robust_stat,
)
from .export import build_payload
from .gate import (
    Calibration,
    StreamHealth,
    SubcarrierBaseline,
    calibrate_empty,
    calibrate_subcarrier,
    check_stream,
    classify_with_calibration,
    classify_with_subcarrier,
)
from .pipeline import (
    build_day,
    build_quality,
    build_sessions,
    classify_ratio,
    default_bedrooms,
    summarize,
)
from .replay import (
    ChainImport,
    from_chain_db,
    make_schedule,
    make_sick_schedule,
    synthetic_day,
    synthetic_series,
    synthetic_trajectories,
)
from .report import hourly_presence, hourly_rooms, render, room_glyph
from .rooms import Registry, Room, is_bedroom_name, load_registry, save_registry
from .schema import (
    DataQuality,
    DayTrajectory,
    Observation,
    RoomSession,
    Transition,
)

__all__ = [
    "CAPABILITY_NOTE",
    "Calibration",
    "ChainImport",
    "DataQuality",
    "DayAssessment",
    "DayTrajectory",
    "EXEMPT_REASONS",
    "Exemption",
    "Finding",
    "HabitBaseline",
    "Observation",
    "Room",
    "RoomSession",
    "RobustStat",
    "Registry",
    "StreamHealth",
    "SubcarrierBaseline",
    "Transition",
    "add_exemption",
    "assess",
    "assess_series",
    "build_baseline",
    "build_day",
    "build_payload",
    "build_quality",
    "build_sessions",
    "calibrate_empty",
    "calibrate_subcarrier",
    "check_stream",
    "classify_ratio",
    "classify_with_calibration",
    "classify_with_subcarrier",
    "day_metrics",
    "default_bedrooms",
    "find_exemption",
    "from_chain_db",
    "hourly_presence",
    "hourly_rooms",
    "load_exemptions",
    "longest_absence_s",
    "make_schedule",
    "make_sick_schedule",
    "metric_label",
    "render",
    "render_assessment",
    "robust_stat",
    "room_glyph",
    "save_exemptions",
    "summarize",
    "synthetic_day",
    "synthetic_series",
    "synthetic_trajectories",
]

__version__ = "0.5.0"
