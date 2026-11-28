"""L6：给 PWA 家属端用的状态包。

APP 不直接读内部数据结构，只读这个 JSON。好处是：
* 换后端（本地脚本 → seed_api）时 APP 一行都不用改；
* 字段名就是契约，测试可以钉住它；
* 所有"能不能下结论"的判断都在这一层做完，页面只负责显示。

关键约定：``judge.exempt_reason`` 非空时，页面显示"已确认"，**不能**显示"正常"——
家属确认过住院的那天，说"一切正常"是误导。
"""

from __future__ import annotations

from datetime import datetime
from typing import Sequence

from .anomaly import CAPABILITY_NOTE, LEVEL_HINTS, LEVEL_LABELS, DayAssessment
from .baseline import HabitBaseline
from .report import hourly_rooms, room_glyph
from .schema import DayTrajectory, Observation

PAYLOAD_VERSION = 1

#: 在家 / 外出 / 数据不可用
PRESENCE_LABELS = {
    "home": "在家",
    "away": "沒人在家",
    "unknown": "状态不明",
}


def _hhmm(dt) -> str:
    return dt.strftime("%H:%M") if dt else ""


def _mins(m: float) -> str:
    m = int(round(m))
    return f"{m} 分钟" if m < 60 else f"{m // 60} 小时 {m % 60:02d} 分"


def _presence_state(t: DayTrajectory) -> str:
    if not t.is_reliable:
        return "unknown"
    if t.active_min < 30.0:
        return "away"
    return "home"


def build_payload(
    t: DayTrajectory,
    assessment: DayAssessment,
    *,
    baseline: HabitBaseline | None = None,
    observations: Sequence[Observation] = (),
    person: str = "",
    tenant: str = "",
    source: str = "device",
) -> dict:
    """一天的状态包。字段名即 APP 契约。"""
    beds = set(baseline.bedrooms) if baseline else set()
    state = _presence_state(t)
    bed_out = t.out_of_bed(beds) if beds else None
    bed_in = t.to_bed(beds) if beds else None
    wake = t.night_wakeups(beds) if beds else []

    band = "".join(hourly_rooms(observations, t.day)) if observations else ""
    rooms = [
        {
            "name": name,
            "glyph": room_glyph(name),
            "minutes": round(sec / 60.0, 1),
            "text": _mins(sec / 60.0),
        }
        for name, sec in sorted(t.per_room_s.items(), key=lambda kv: -kv[1])
    ]

    learning = {}
    if baseline is not None:
        learning = {
            "ready": baseline.ready,
            "progress": baseline.progress_text(),
            "n_days": baseline.n_days,
            "min_days": baseline.min_days,
            "remaining": baseline.remaining_days,
        }

    return {
        "version": PAYLOAD_VERSION,
        "generated": datetime.now().isoformat(timespec="seconds"),
        "tenant": tenant or (baseline.tenant if baseline else ""),
        "person": person,
        "source": source,
        "day": t.day.isoformat(),
        "presence": {
            "state": state,
            "label": PRESENCE_LABELS[state],
        },
        "judge": {
            "level": assessment.level,
            "label": LEVEL_LABELS.get(assessment.level, "?"),
            "hint": LEVEL_HINTS.get(assessment.level, ""),
            "emergency": assessment.emergency,
            "exempt_reason": assessment.exempt_reason,
            "reliable": assessment.reliable,
            "findings": [
                {
                    "label": f.label,
                    "detail": f.detail,
                    "level": LEVEL_LABELS.get(f.severity, "?"),
                    "kind": f.kind,
                }
                for f in assessment.top_findings()
                if f.severity > 0 or f.kind == "exempt"
            ],
        },
        "routine": {
            "out_of_bed": _hhmm(bed_out),
            "to_bed": _hhmm(bed_in),
            "last_seen": _hhmm(t.last_presence),
            "active_text": _mins(t.active_min),
            "active_minutes": round(t.active_min, 1),
            "wakeups": len(wake),
            "bedrooms": sorted(beds),
            "has_bedroom": bool(beds),
        },
        "band": band,
        "rooms": rooms,
        "data": {
            "reliable": t.is_reliable,
            "coverage_pct": round(t.coverage * 100),
            "problems": t.problems(),
        },
        "learning": learning,
        "capability_note": CAPABILITY_NOTE,
    }
