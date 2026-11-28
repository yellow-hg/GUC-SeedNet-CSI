"""L6：每日活动报告（Markdown）。

写作口径（沿用 app/README-app.md 的家属端原则）：
不出现 CSI / probs9 / embedding / ratio / session 这类工程词。
设备的异常说成"传感器没数据"，不抛术语、不抛堆栈。

三条硬规矩：
1. **数据来源必须写在报告里**。合成数据、代理重建、真实采集，
   三者读起来不能长得一样。
2. **数据不足的横幅在最前面**，不允许家属读到第三屏才发现不可信。
3. **图要画真实有动态范围的量**。独居老人几乎整天在家，所以
   "有人/无人"比例条全天都是同一档，等于没画。真正有信息量的是
   **这一小时待在哪间屋**——那才是"行动轨迹"。
"""

from __future__ import annotations

from datetime import date
from typing import Sequence

from .schema import MIN_COVERAGE, DayTrajectory, Observation

_SOURCE_LABEL = {
    "synthetic": "🧪 合成数据（管线验证用，**不是真实居家记录**）",
    "chain_proxy": "🔶 历史数据代理重建（原始事件未存「有人/无人」，结论精度有限）",
    "device": "🟢 设备实时采集",
}

#: 房间 → 字形。按语义分组，同一类房间共用一个字形。
_ROOM_GLYPHS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("卧", "床", "睡"), "▓"),
    (("厅", "客", "厨", "餐", "书"), "█"),
    (("卫", "浴", "厕"), "░"),
)
_FALLBACK_GLYPH = "▒"

#: 夜间空白短于这个分钟数就不必解释（人还在活动）
_BEDTIME_GAP_MIN = 30.0


def room_glyph(room: str) -> str:
    for keys, g in _ROOM_GLYPHS:
        if any(k in room for k in keys):
            return g
    return _FALLBACK_GLYPH


def hourly_presence(observations: Sequence[Observation], day: date) -> list[float | None]:
    """24 小时 → 每小时的有人比例（None = 无数据）。给 APP / 统计用。"""
    seen = [0] * 24
    hit = [0] * 24
    for o in observations:
        if o.ts.date() != day:
            continue
        h = o.ts.hour
        if o.state == "unknown":
            continue
        seen[h] += 1
        hit[h] += 1 if o.is_present else 0
    return [(hit[h] / seen[h]) if seen[h] else None for h in range(24)]


def hourly_rooms(observations: Sequence[Observation], day: date) -> list[str]:
    """24 格：这一小时主要待在哪间屋。

    ``·`` = 确认无人，`` ``（空格）= 传感器无数据。
    这两者必须区分开——把"没数据"画成"没人"就是红线 1 的图表版。
    """
    seen = [0] * 24
    per_room: list[dict[str, int]] = [{} for _ in range(24)]
    for o in observations:
        if o.ts.date() != day:
            continue
        h = o.ts.hour
        seen[h] += 1
        if o.is_present:
            per_room[h][o.room] = per_room[h].get(o.room, 0) + 1

    cells: list[str] = []
    for h in range(24):
        if seen[h] == 0:
            cells.append(" ")
        elif not per_room[h]:
            cells.append("·")
        else:
            room = max(per_room[h].items(), key=lambda kv: kv[1])[0]
            cells.append(room_glyph(room))
    return cells


def _legend(rooms: Sequence[str]) -> str:
    parts = [f"`{room_glyph(r)}` {r}" for r in sorted(rooms)]
    parts.append("`·` 无人")
    parts.append("空格 = 传感器无数据")
    return " · ".join(parts)


def _hm(dt) -> str:
    return dt.strftime("%H:%M") if dt else "—"


def _mins(seconds: float) -> str:
    m = int(round(seconds / 60.0))
    if m < 60:
        return f"{m} 分钟"
    return f"{m // 60} 小时 {m % 60:02d} 分"


def _opening_sentence(t: DayTrajectory, bedrooms: set[str]) -> str:
    """一句话总结。家属只读这一句也能知道今天怎么样。"""
    if not t.sessions:
        return "今天没有检测到活动记录。"

    # 数据不可信时不许替家属下结论——尤其不许说"夜里没起夜"，
    # 因为那可能是夜间压根没有数据。
    if not t.is_reliable:
        return "本日数据不完整，作息与起夜都无法可靠判断，请以实际观察为准。"

    bits: list[str] = []
    if bedrooms:
        ob = t.out_of_bed(bedrooms)
        bits.append(f"{_hm(ob)} 起床" if ob else "没检测到起床")
    else:
        bits.append("未配置卧室，无法判断起床时间")

    bits.append(f"全天在家 {_mins(t.active_s)}")

    if bedrooms:
        wake = t.night_wakeups(bedrooms)
        bits.append(f"夜里起夜 {len(wake)} 次" if wake else "夜里没起夜")

    return "，".join(bits) + "。"


def _quality_banner(t: DayTrajectory) -> list[str]:
    if t.is_reliable:
        q = t.quality
        return [
            f"> 数据状态：正常（最差房间覆盖率 {t.coverage:.0%}，"
            f"观测 {_hm(q.first_ts)}–{_hm(q.last_ts)}）",
            "",
        ]
    lines = [
        "> ⚠️ **本日数据不足，以下内容仅供参考，不参与习惯学习。**",
        ">",
    ]
    for p in t.problems():
        lines.append(f"> - {p}")
    lines.append("")
    return lines


def _room_table(t: DayTrajectory) -> list[str]:
    if not t.per_room_s:
        return ["（今天没有房间活动记录）", ""]
    total = sum(t.per_room_s.values()) or 1.0
    out = ["| 房间 | 停留时长 | 占比 |", "|---|---:|---:|"]
    for room, sec in sorted(t.per_room_s.items(), key=lambda kv: -kv[1]):
        out.append(f"| {room} | {_mins(sec)} | {sec / total:.0%} |")
    out.append("")
    return out


def _timeline(t: DayTrajectory, limit: int = 40) -> list[str]:
    sessions = sorted(t.sessions, key=lambda s: s.start)
    if not sessions:
        return ["（无活动记录）", ""]

    out = ["| 时间 | 房间 | 时长 |", "|---|---|---:|"]
    for s in sessions[:limit]:
        out.append(f"| {s.start:%H:%M}–{s.end:%H:%M} | {s.room} | {_mins(s.duration_s)} |")
    if len(sessions) > limit:
        out.append(f"| … | 另有 {len(sessions) - limit} 段活动 | |")
    out.append("")
    return out


def _room_quality_table(t: DayTrajectory) -> list[str]:
    if not t.room_quality:
        return []
    out = ["| 房间 | 覆盖率 | 断流 | 最长断流 | 观测点 |", "|---|---:|---:|---:|---:|"]
    for name, q in sorted(t.room_quality.items(), key=lambda kv: -kv[1].coverage):
        flag = "" if q.n_observations and q.coverage >= MIN_COVERAGE else " ⚠️"
        out.append(
            f"| {name}{flag} | {q.coverage:.0%} | {q.n_blackouts} 次 | "
            f"{_mins(q.longest_blackout_s)} | {q.n_observations} |"
        )
    out.append("")
    return out


def render(
    t: DayTrajectory,
    observations: Sequence[Observation] = (),
    *,
    person: str = "",
    bedrooms: set[str] | None = None,
    source: str = "device",
    assessment=None,
) -> str:
    """渲染一份 Markdown 日报告。

    ``assessment`` 是 :class:`watchman_life.anomaly.DayAssessment`，
    给了就插一节「今日判断」——放在概览之前，因为那是家属最想先看到的。
    """
    bedrooms = set(bedrooms or ())
    q = t.quality
    who = f"{person}的" if person else ""
    L: list[str] = []

    L.append(f"# 守望 · {t.day.isoformat()} {who}活动报告")
    L.append("")
    if src := _SOURCE_LABEL.get(source):
        L.append(f"> 数据来源：{src}")
        L.append("")

    # --- 数据质量横幅放在最前
    L.extend(_quality_banner(t))

    L.append(f"**今日一句话**：{_opening_sentence(t, bedrooms)}")
    L.append("")

    if assessment is not None:
        from .anomaly import render_assessment

        L.append("## 今日判断")
        L.append("")
        L.append(render_assessment(assessment))

    # --- 概览
    n_wake = len(t.night_wakeups(bedrooms)) if bedrooms else None
    L.append("## 概览")
    L.append("")
    L.append("| 项目 | 结果 |")
    L.append("|---|---|")
    L.append(f"| 起床时间 | {_hm(t.out_of_bed(bedrooms) if bedrooms else None)} |")
    L.append(f"| 就寝时间 | {_hm(t.to_bed(bedrooms) if bedrooms else None)} |")
    L.append(f"| 末次活动 | {_hm(t.last_presence)} |")
    L.append(f"| 在家时长 | {_mins(t.active_s)} |")
    L.append(f"| 在家占比 | {t.active_ratio:.0%}（占观测时段） |")
    L.append(f"| 夜间起夜 | {'无法判断' if n_wake is None else f'{n_wake} 次'} |")
    L.append(f"| 活动段 / 房间转移 | {len(t.sessions)} 段 / {len(t.transitions)} 次 |")
    L.append("")
    if not bedrooms:
        L.append(
            "> 未配置卧室房间，「起床 / 就寝 / 起夜」无法判断。"
            "房间名含「卧 / 床 / 睡」会自动识别为卧室。"
        )
        L.append("")

    # --- 所在房间时间带（这才是"轨迹"的可视图）
    if observations:
        cells = hourly_rooms(observations, t.day)
        rooms_present = [o.room for o in observations if o.ts.date() == t.day]
        L.append("## 全天所在房间")
        L.append("")
        L.append("```")
        L.append("     0   3   6   9  12  15  18  21  ")
        L.append("     |   |   |   |   |   |   |   |  ")
        L.append("     " + "".join(cells))
        L.append("```")
        L.append(_legend(list(dict.fromkeys(rooms_present))))
        L.append("")

    # --- 轨迹明细
    L.append("## 行动轨迹")
    L.append("")
    if len(t.per_room_s) == 1 and not t.transitions:
        L.append(
            "> 当前只接入了 1 个房间，只能判断「这间屋里有没有人」，"
            "无法形成跨房间轨迹。"
        )
        L.append("")
    L.extend(_timeline(t))

    # --- 房间停留
    L.append("## 房间停留")
    L.append("")
    L.extend(_room_table(t))

    # --- 夜间
    L.append("## 夜间")
    L.append("")
    wake = t.night_wakeups(bedrooms) if bedrooms else []
    if not bedrooms:
        L.append("房间信息不足，无法判断夜里是否起夜。")
    elif not t.is_reliable:
        L.append("夜间数据不完整，无法判断是否起夜——**不要据此认为夜里一切正常**。")
    elif wake:
        L.append("| 时间 | 房间 | 时长 |")
        L.append("|---|---|---:|")
        for s in wake:
            L.append(f"| {s.start:%H:%M} | {s.room} | {_mins(s.duration_s)} |")
    else:
        L.append("夜间没有检测到持续时间较长的起身活动。")
    L.append("")
    gap = t.bedtime_gap_min()
    if gap is not None and gap >= _BEDTIME_GAP_MIN:
        L.append(
            f"末次活动之后到观测结束时，有 **{_mins(gap * 60)}** 没有检测到活动。"
            "这段时间可能是已经睡下，也可能是出门了——单靠「有没有人」无法区分，"
            "需要家属确认。"
        )
        L.append("")

    # --- 数据质量
    L.append("## 数据质量")
    L.append("")
    rq = _room_quality_table(t)
    if rq:
        L.extend(rq)
    L.append("| 项目 | 结果 |")
    L.append("|---|---|")
    L.append(f"| 总体覆盖率（取最差房间） | {t.coverage:.0%}（下限 {MIN_COVERAGE:.0%}） |")
    L.append(f"| 观测时段 | {_hm(q.first_ts)} – {_hm(q.last_ts)} |")
    L.append(f"| 观测点数 | {q.n_observations} 个（其中状态不明 {q.n_unknown} 个） |")
    L.append(f"| 断流合计 | {q.n_blackouts} 次 |")
    L.append(f"| 最长断流 | {_mins(q.longest_blackout_s)} |")
    L.append("")

    L.append("---")
    L.append(
        "*本报告由守望本地生成，不上传任何数据。"
        "「有人/无人」由 Wi-Fi 信号判断，不采集图像或声音。"
        "数据不足的日子不会进入习惯学习。*"
    )
    L.append("")
    return "\n".join(L)
