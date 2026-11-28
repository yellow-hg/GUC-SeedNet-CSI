"""M3：异常分级与上报判定。

## 判定顺序是硬的，不能颠倒

    1. 数据可信度   → 不可信只报「设备问题」，不报「人出事」
    2. 家属豁免     → 确认过「出门/住院」的当天不判
    3. 应有活动但完全没有
    4. 偏离度 + 连续天数

反过来的话，一定会把"传感器坏了"报成"人出事了"——这是这类产品的头号事故。

## 连续偏离才升级

单日偶发（睡懒觉、来客、感冒）不该打扰任何人。所以：
单日 1 次偏离最多到「观察」，连续 2 天到「提醒」，连续 3 天到「上报」。

## 能力边界（必须对外说清）

本层只有「有人 / 无人」两态。**判不了跌倒、昏迷、呼吸骤停**——
人躺在地上仍然是"有人"，在信号上和坐着没有区别。

所以不存在"跌倒急症通道"。唯一敢叫急症的是：**凌晨连续数小时完全无人**
（一直在家的人，凌晨家里空了），以及设备整块离线。
这条边界写在 `CAPABILITY_NOTE` 里，报告与 APP 都应照抄，不许扩写成"能检测跌倒"。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Iterable, Sequence

from .baseline import HabitBaseline, day_metrics, metric_label
from .schema import DayTrajectory

# ---------------------------------------------------------------- 阈值

#: 单日偏离到「观察」
Z_OBSERVE: float = 2.0

#: 单日强偏离，直接到「提醒」
Z_STRONG: float = 3.5

#: 连续这么多个偏离日 → 提醒
STREAK_NOTICE: int = 2

#: 连续这么多个偏离日 → 上报
STREAK_ALERT: int = 3

#: 全天有人时长低于此（分钟）→ 视为「整天没人」
EMPTY_DAY_MIN: float = 30.0

#: 有人在但没离开卧室超过此值（分钟）→ 「整天没离开卧室」
BEDRIDDEN_MIN: float = 360.0

#: 凌晨窗口内连续无人超过此值（分钟）→ 急症
NIGHT_ABSENT_MIN: float = 300.0

#: 凌晨窗口
NIGHT_WINDOW: tuple[int, int] = (0, 6)

LEVEL_LABELS: dict[int, str] = {
    0: "正常",
    1: "观察",
    2: "提醒",
    3: "上报",
}

LEVEL_HINTS: dict[int, str] = {
    0: "没有需要处理的事项。",
    1: "记入报告，不通知任何人。",
    2: "在 APP 内提醒，不推送。",
    3: "需要家属关注，会推送通知。",
}

CAPABILITY_NOTE: str = (
    "本系统只判断「屋里有没有人」，判断不了跌倒、昏迷或呼吸异常——"
    "人倒在地上仍然是「有人」。急症提示只覆盖两种：凌晨长时间完全无人、设备整块离线。"
)

#: 家属一键确认的选项
EXEMPT_REASONS: tuple[str, ...] = ("出门", "住院", "来客", "设备维修", "其他")


# ---------------------------------------------------------------- 豁免


@dataclass(slots=True)
class Exemption:
    """家属对某一天的一键确认。被确认的当天不判异常，**也不进基线**。"""

    day: str
    reason: str
    tenant: str = ""
    created: str = ""

    def to_dict(self) -> dict:
        return {
            "day": self.day,
            "reason": self.reason,
            "tenant": self.tenant,
            "created": self.created,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Exemption":
        return cls(
            day=d["day"],
            reason=d.get("reason", "其他"),
            tenant=d.get("tenant", ""),
            created=d.get("created", ""),
        )


def load_exemptions(path: str | Path) -> list[Exemption]:
    p = Path(path)
    if not p.exists():
        return []
    raw = json.loads(p.read_text(encoding="utf-8"))
    items = raw.get("exemptions", []) if isinstance(raw, dict) else raw
    return [Exemption.from_dict(x) for x in items]


def save_exemptions(path: str | Path, items: Sequence[Exemption]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps(
            {"exemptions": [x.to_dict() for x in items]}, ensure_ascii=False, indent=2
        ),
        encoding="utf-8",
    )
    return p


def add_exemption(
    path: str | Path, day: str, reason: str, tenant: str = ""
) -> Exemption:
    """记录一条家属确认。同一天同租户重复添加时后写覆盖。"""
    if reason not in EXEMPT_REASONS:
        raise ValueError(f"未知的确认原因：{reason}（可选：{'、'.join(EXEMPT_REASONS)}）")
    items = [x for x in load_exemptions(path) if not (x.day == day and x.tenant == tenant)]
    ex = Exemption(
        day=day,
        reason=reason,
        tenant=tenant,
        created=datetime.now().isoformat(timespec="seconds"),
    )
    items.append(ex)
    save_exemptions(path, items)
    return ex


def find_exemption(
    items: Iterable[Exemption], day: str | date, tenant: str = ""
) -> Exemption | None:
    key = day.isoformat() if isinstance(day, date) else day
    for x in items:
        if x.day == key and x.tenant == tenant:
            return x
    return None


# ---------------------------------------------------------------- 结论


@dataclass(slots=True)
class Finding:
    """一条发现。severity 是它对当天等级的贡献。"""

    kind: str  # data / exempt / no_presence / no_out_of_bed / deviate / emergency
    label: str
    detail: str
    severity: int = 0
    metric: str = ""
    value: float | None = None
    z: float | None = None
    streak: int = 0

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "label": self.label,
            "detail": self.detail,
            "severity": self.severity,
            "level": LEVEL_LABELS.get(self.severity, "?"),
            "metric": self.metric,
            "value": None if self.value is None else round(self.value, 2),
            "z": None if self.z is None else round(self.z, 2),
            "streak": self.streak,
        }


@dataclass(slots=True)
class DayAssessment:
    day: date
    tenant: str = ""
    level: int = 0
    emergency: bool = False
    reliable: bool = True
    exempt_reason: str = ""
    findings: list[Finding] = field(default_factory=list)

    @property
    def level_label(self) -> str:
        return LEVEL_LABELS.get(self.level, "?")

    @property
    def max_z(self) -> float | None:
        zs = [abs(f.z) for f in self.findings if f.z is not None]
        return max(zs) if zs else None

    def top_findings(self) -> list[Finding]:
        return sorted(self.findings, key=lambda f: (-f.severity, -abs(f.z or 0.0)))

    def reasons(self) -> list[str]:
        return [f"{f.label}：{f.detail}" for f in self.top_findings()]

    def to_dict(self, *, include_note: bool = True) -> dict:
        d = {
            "day": self.day.isoformat(),
            "tenant": self.tenant,
            "level": self.level,
            "level_label": self.level_label,
            "level_hint": LEVEL_HINTS.get(self.level, ""),
            "emergency": self.emergency,
            "reliable": self.reliable,
            "exempt_reason": self.exempt_reason,
            "findings": [f.to_dict() for f in self.top_findings()],
        }
        if include_note:
            d["capability_note"] = CAPABILITY_NOTE
        return d


# ---------------------------------------------------------------- 工具


def longest_absence_s(t: DayTrajectory, start_h: int, end_h: int) -> float:
    """把窗口裁出来，求其中最长的一段"确认无人"。

    窗口内的空白只有在数据可信时才有意义；调用方必须先查 ``t.is_reliable``。
    """
    base = datetime.combine(t.day, time(0, 0))
    w0 = base + timedelta(hours=start_h)
    w1 = base + timedelta(hours=end_h)

    ivs: list[tuple[datetime, datetime]] = []
    for s in t.sessions:
        a, b = max(s.start, w0), min(s.end, w1)
        if b > a:
            ivs.append((a, b))
    ivs.sort()

    longest = 0.0
    cur = w0
    for a, b in ivs:
        longest = max(longest, (a - cur).total_seconds())
        cur = max(cur, b)
    longest = max(longest, (w1 - cur).total_seconds())
    return longest


def _streak(metric: str, history: Sequence[DayAssessment]) -> int:
    """同一指标连续多少天偏离（不含当天）。"""
    n = 0
    for prev in reversed(history):
        hit = any(
            f.kind == "deviate" and f.metric == metric and f.z is not None and abs(f.z) > Z_OBSERVE
            for f in prev.findings
        )
        if not hit:
            break
        n += 1
    return n


def _fmt_minutes(m: float) -> str:
    m = int(round(m))
    return f"{m} 分钟" if m < 60 else f"{m // 60} 小时 {m % 60:02d} 分"


def _metric_base(metric: str) -> str:
    """``room_min:主卧`` → ``room_min``。判断单位必须看基础名，不能看整串。"""
    return metric.split(":", 1)[0]


def _unit_of(metric: str) -> str:
    base = _metric_base(metric)
    if base in ("wake_min", "bed_min"):
        return "clock"
    if base == "wakeups":
        return "次"
    if base.endswith("_min"):
        return "分钟"
    return ""


def _val_str(metric: str, v: float) -> str:
    """数值部分（不带单位）。时刻类输出 HH:MM。"""
    if _unit_of(metric) == "clock":
        m = int(round(v)) % (24 * 60)
        return f"{m // 60:02d}:{m % 60:02d}"
    return f"{int(round(v))}"


def _with_unit(metric: str, v: float) -> str:
    s = _val_str(metric, v)
    u = _unit_of(metric)
    return s if u in ("", "clock") else f"{s} {u}"


# ---------------------------------------------------------------- 主判定


def assess(
    t: DayTrajectory,
    baseline: HabitBaseline,
    *,
    history: Sequence[DayAssessment] = (),
    exemption: Exemption | None = None,
    tenant: str = "",
) -> DayAssessment:
    """评估一天。返回等级、发现项与理由。

    调用前 ``baseline.ready`` 必须为真；学不够就判异常是制造噪音。
    """
    a = DayAssessment(day=t.day, tenant=tenant or baseline.tenant)

    # ---- 1) 数据可信度：不可信只报设备，不报行为
    if not t.is_reliable:
        a.reliable = False
        a.level = 1
        a.findings = [
            Finding(
                kind="data",
                label="设备数据不完整",
                detail="；".join(t.problems()) or "覆盖率不足",
                severity=1,
            )
        ]
        return a

    # ---- 2) 家属确认：当天不判
    if exemption is not None:
        a.exempt_reason = exemption.reason
        a.level = 0
        a.findings = [
            Finding(
                kind="exempt",
                label=f"家属已确认：{exemption.reason}",
                detail="按确认处理，不判异常，也不计入习惯基线",
                severity=0,
            )
        ]
        return a

    beds = set(baseline.bedrooms)
    m = day_metrics(t, beds)

    # ---- 3) 应有活动但完全没有
    if t.active_min < EMPTY_DAY_MIN:
        a.findings.append(
            Finding(
                kind="no_presence",
                label="整天没检测到人",
                detail=(
                    f"全天有人仅 {_fmt_minutes(t.active_min)}。"
                    "可能是出门，也可能是别的情况——单靠有没有人无法区分，需要家属确认"
                ),
                severity=2,
            )
        )

    # ---- 4) 有人，但整天没离开卧室
    if beds and m.get("wake_min") is None and t.active_min >= BEDRIDDEN_MIN:
        dwell = max(t.per_room_s.items(), key=lambda kv: kv[1]) if t.per_room_s else ("卧室", 0)
        a.findings.append(
            Finding(
                kind="no_out_of_bed",
                label="整天没离开卧室",
                detail=(
                    f"全天有人 {_fmt_minutes(t.active_min)}，但一直在「{dwell[0]}」，"
                    "没有出现离开卧室的活动"
                ),
                severity=3,
            )
        )

    # ---- 5) 偏离度 + 连续天数
    for metric, val in sorted(m.items()):
        if val is None:
            continue
        stat = baseline.metrics.get(metric)
        if stat is None:
            continue
        z = stat.z(val)
        if abs(z) <= Z_OBSERVE:
            continue

        streak = _streak(metric, history) + 1
        sev = 1
        if abs(z) > Z_STRONG:
            sev = 2
        if streak >= STREAK_ALERT:
            sev = 3
        elif streak >= STREAK_NOTICE:
            sev = max(sev, 2)

        lo, hi = stat.ok_range(2.0)
        a.findings.append(
            Finding(
                kind="deviate",
                metric=metric,
                label=metric_label(metric),
                detail=(
                    f"当天 {_with_unit(metric, val)}，"
                    f"平时约 {_with_unit(metric, stat.median)}"
                    f"（正常 {_val_str(metric, lo)}~{_with_unit(metric, hi)}），"
                    f"偏离 {z:+.1f}σ"
                    + (f"，已连续 {streak} 天" if streak > 1 else "")
                ),
                severity=sev,
                value=val,
                z=z,
                streak=streak,
            )
        )

    # ---- 6) 急症：凌晨连续长时间完全无人
    #
    # 只在"白天有人、凌晨却空着"时才算。整天都没人的情况已经由
    # no_presence 报过了，再叠一条"凌晨无人"只是重复计数。
    n0, n1 = NIGHT_WINDOW
    gap_min = longest_absence_s(t, n0, n1) / 60.0
    if gap_min >= NIGHT_ABSENT_MIN and t.active_min >= EMPTY_DAY_MIN:
        a.emergency = True
        a.findings.append(
            Finding(
                kind="emergency",
                label="凌晨长时间没有检测到人",
                detail=(
                    f"{n0:02d}:00–{n1:02d}:00 之间连续 {_fmt_minutes(gap_min)} 没有检测到人。"
                    "一直在家的人凌晨家里空了，需要立刻确认"
                ),
                severity=3,
            )
        )

    a.level = max((f.severity for f in a.findings), default=0)
    return a


def assess_series(
    trajs: Sequence[DayTrajectory],
    baseline: HabitBaseline,
    *,
    exemptions: Sequence[Exemption] = (),
    tenant: str = "",
) -> list[DayAssessment]:
    """连续多天评估，自动带上历史以计算连续天数。"""
    out: list[DayAssessment] = []
    for t in sorted(trajs, key=lambda x: x.day):
        ex = find_exemption(exemptions, t.day, tenant or baseline.tenant)
        out.append(
            assess(
                t,
                baseline,
                history=out,
                exemption=ex,
                tenant=tenant or baseline.tenant,
            )
        )
    return out


# ---------------------------------------------------------------- 呈现


def render_assessment(a: DayAssessment, *, max_items: int = 6) -> str:
    """一段给报告/APP 用的 Markdown 异常说明。"""
    L: list[str] = []
    head = f"**{a.level_label}**"
    if a.emergency:
        head = "**急症** · " + head
    L.append(f"今日判定：{head}。{LEVEL_HINTS.get(a.level, '')}")
    L.append("")

    if a.exempt_reason:
        L.append(f"> 家属已确认当天情况：**{a.exempt_reason}**。本日不判异常，也不计入习惯基线。")
        L.append("")
        return "\n".join(L)

    if not a.reliable:
        L.append("> 数据不完整，本次只提示设备问题，不对行为下结论。")
        L.append("")

    items = [f for f in a.top_findings() if f.severity > 0][:max_items]
    if items:
        L.append("| 项目 | 情况 | 级别 |")
        L.append("|---|---|---|")
        for f in items:
            L.append(f"| {f.label} | {f.detail} | {LEVEL_LABELS.get(f.severity, '?')} |")
    else:
        L.append("没有发现需要提示的情况。")
    L.append("")
    L.append(f"*{CAPABILITY_NOTE}*")
    L.append("")
    return "\n".join(L)
