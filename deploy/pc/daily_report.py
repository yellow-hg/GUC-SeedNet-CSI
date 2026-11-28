#!/usr/bin/env python3
"""每日活动报告 + 习惯异常检测（全部本地，纯统计）。

输入：data/presence/YYYY-MM-DD.jsonl（由 presence_logger.py 写）
输出：data/reports/YYYY-MM-DD.md + 控制台摘要

习惯模型（"AI 自主学习"的可落地版本）：
  取最近 N 天（默认 14 天，不含当天）的稳健统计量——
    起床时间、最后一次见到人的时间、离开次数、最长离开时长
  用 中位数 + 3×MAD（中位数绝对偏差）作为"个人习惯的正常范围"，
  当天指标越界即告警。这比均值+标准差抗离群点，也无需训练、可解释、可本地跑。

告警规则（都基于同一套历史基线，前 3 天数据不足时只报"在建基线"）：
  wake_late      起床显著晚于习惯（默认阈值 ≥30 分钟且 >3σ）
  no_activity    全天在室时长 < 30 分钟（可能没起床/没检测到）
  away_too_long  单次离开超过习惯最大值或 6 小时（白天）
  night_leave    00:00–05:00 离开且 30 分钟内未回（夜间异常）
  never_left     全天未检测到离开（可能是数据问题，不是行为问题）
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from datetime import datetime, timedelta

ROOT = r"F:\newwork\watchman_seed\data"
PRES = os.path.join(ROOT, "presence")
REPORTS = os.path.join(ROOT, "reports")

WAKE_LATE_MIN = 30       # 起床晚于习惯至少 30 分钟才报
NO_ACTIVITY_MIN = 30     # 全天在室 < 30 分钟视为异常
AWAY_LONG_H = 6          # 白天单次离开 > 6 小时告警
MIN_BASELINE_DAYS = 3    # 至少 3 天历史才敢下习惯结论


def load_day(day: str) -> list[dict]:
    path = os.path.join(PRES, f"{day}.jsonl")
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    rows.sort(key=lambda r: r.get("t", ""))
    return rows


def intervals(rows: list[dict], day: str) -> list[tuple[datetime, datetime]]:
    """把事件还原成"有人"区间列表。"""
    out: list[tuple[datetime, datetime]] = []
    start = None
    for r in rows:
        p = r.get("presence")
        if p is None:
            continue
        t = datetime.fromisoformat(r["t"])
        if p and start is None:
            start = t
        elif not p and start is not None:
            out.append((start, t))
            start = None
    if start is not None:
        end = datetime.fromisoformat(f"{day}T23:59:59")
        last = datetime.fromisoformat(rows[-1]["t"]) if rows else end
        out.append((start, max(end, last)))
    return out


def day_stats(rows: list[dict], day: str) -> dict:
    ivs = intervals(rows, day)
    zero = datetime.fromisoformat(f"{day}T00:00:00")
    total = sum((b - a).total_seconds() / 60 for a, b in ivs)
    first = ivs[0][0] if ivs else None
    last = ivs[-1][1] if ivs else None
    gaps = []
    for i in range(len(ivs) - 1):
        gaps.append((ivs[i + 1][0] - ivs[i][1]).total_seconds() / 60)
    night_leave = False
    for a, b in ivs[:-1]:
        pass
    # 夜间离开：某次"离开"发生在 0:00-5:00 且下次回来 > 30 分钟
    for i in range(len(ivs) - 1):
        left = ivs[i][1]
        back = ivs[i + 1][0]
        if 0 <= left.hour < 5 and (back - left).total_seconds() > 30 * 60:
            night_leave = True
    return {
        "day": day,
        "has_data": bool(rows),
        "intervals": len(ivs),
        "present_min": round(total, 1),
        "first_seen": first.strftime("%H:%M") if first else None,
        "last_seen": last.strftime("%H:%M") if last else None,
        "away_cnt": len(gaps),
        "away_max_min": round(max(gaps), 1) if gaps else 0.0,
        "night_leave": night_leave,
        "first_seen_dt": first,
        "last_seen_dt": last,
    }


def collect_history(n_days: int, today: str) -> list[dict]:
    out = []
    d0 = datetime.fromisoformat(today)
    for i in range(1, n_days + 1):
        d = (d0 - timedelta(days=i)).strftime("%Y-%m-%d")
        rows = load_day(d)
        if rows:
            s = day_stats(rows, d)
            if s["present_min"] > 0:
                out.append(s)
    return out


def mad(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    m = statistics.median(values)
    return statistics.median([abs(v - m) for v in values])


def habit_baseline(hist: list[dict]) -> dict:
    """从历史算个人习惯：起床/最后一次出现/离开次数/最长离开。"""
    if not hist:
        return {}
    wakes = [datetime.strptime(h["first_seen"], "%H:%M") for h in hist if h["first_seen"]]
    lasts = [datetime.strptime(h["last_seen"], "%H:%M") for h in hist if h["last_seen"]]
    wake_min = [d.hour * 60 + d.minute for d in wakes]
    last_min = [d.hour * 60 + d.minute for d in lasts]
    base = {
        "days": len(hist),
        "wake_med": round(statistics.median(wake_min)) if wake_min else None,
        "wake_mad": round(mad(wake_min)) if wake_min else None,
        "last_med": round(statistics.median(last_min)) if last_min else None,
        "away_med": round(statistics.median([h["away_cnt"] for h in hist]), 1),
        "away_max_med": round(statistics.median([h["away_max_min"] for h in hist]), 1),
    }
    return base


def detect(s: dict, base: dict) -> list[dict]:
    alerts: list[dict] = []
    if not s["has_data"]:
        alerts.append({"code": "no_data", "level": "warn", "msg": "今天没有收到任何状态记录（设备未启动？）"})
        return alerts
    if s["present_min"] < NO_ACTIVITY_MIN:
        alerts.append({"code": "no_activity", "level": "high",
                       "msg": f"全天在室仅 {s['present_min']:.0f} 分钟，可能未起床或未检测到人"})
    if not base or base.get("days", 0) < MIN_BASELINE_DAYS:
        alerts.append({"code": "baseline_building", "level": "info",
                       "msg": f"习惯基线建立中（已有 {base.get('days', 0)} 天，需 ≥{MIN_BASELINE_DAYS} 天）"})
        return alerts
    if s["first_seen"] and base.get("wake_med") is not None:
        cur = int(s["first_seen"][:2]) * 60 + int(s["first_seen"][3:])
        diff = cur - base["wake_med"]
        sigma = base.get("wake_mad") or 0
        limit = max(WAKE_LATE_MIN, 3 * sigma)
        if diff > limit:
            alerts.append({"code": "wake_late", "level": "high",
                           "msg": f"今天 {s['first_seen']} 才检测到起床，比习惯（约 "
                                  f"{base['wake_med']//60:02d}:{base['wake_med']%60:02d}）晚 {diff:.0f} 分钟"})
    if s["away_max_min"] > AWAY_LONG_H * 60:
        alerts.append({"code": "away_too_long", "level": "high",
                       "msg": f"单次离开 {s['away_max_min']/60:.1f} 小时（习惯上限约 "
                              f"{base.get('away_max_med', 0)/60:.1f} 小时）"})
    if s["night_leave"]:
        alerts.append({"code": "night_leave", "level": "medium",
                       "msg": "凌晨 00:00–05:00 离开超过 30 分钟"})
    if s["away_cnt"] == 0 and s["present_min"] > 600:
        alerts.append({"code": "never_left", "level": "info",
                       "msg": "全天未检测到离开（若是真的请忽略；也可能是数据质量问题）"})
    return alerts


def render(s: dict, base: dict, alerts: list[dict], hist_days: int) -> str:
    L = []
    L.append(f"# 守望 · 每日活动报告 · {s['day']}\n")
    L.append("## 今日概况\n")
    if not s["has_data"]:
        L.append("- 今天没有任何状态记录。\n")
    else:
        L.append(f"- 首次检测到有人：**{s['first_seen'] or '—'}**")
        L.append(f"- 最后一次检测到有人：**{s['last_seen'] or '—'}**")
        L.append(f"- 在室总时长：**{s['present_min']:.0f} 分钟**（约 {s['present_min']/60:.1f} 小时）")
        L.append(f"- 离开次数：**{s['away_cnt']}** 次，最长一次 **{s['away_max_min']:.0f} 分钟**")
        L.append(f"- 有人/无人区段数：{s['intervals']}\n")
    L.append("## 个人习惯基线\n")
    if base and base.get("days"):
        L.append(f"- 基线天数：{base['days']} 天（最近 {hist_days} 天内有效天数）")
        if base.get("wake_med") is not None:
            L.append(f"- 习惯起床时间：约 **{base['wake_med']//60:02d}:{base['wake_med']%60:02d}**"
                     f"（波动 MAD ≈ {base['wake_mad']} 分钟）")
        L.append(f"- 习惯离开次数：约 {base['away_med']:.0f} 次/天；最长离开约 {base['away_max_med']:.0f} 分钟")
    else:
        L.append("- 还没有足够历史，基线建立中。\n")
    L.append("\n## 异常与提醒\n")
    if not alerts:
        L.append("- 无异常，今天符合个人习惯。\n")
    else:
        for a in alerts:
            icon = {"high": "🔴", "medium": "🟠", "warn": "🟡", "info": "ℹ️"}.get(a["level"], "•")
            L.append(f"- {icon} **{a['code']}**：{a['msg']}")
        L.append("")
    L.append("\n---\n")
    L.append("> 数据来源：ESP32 CSI 有人/无人判定（无摄像头、无穿戴）。")
    L.append("> 习惯基线用中位数+MAD 稳健统计，全部在本地计算，不上传云端。")
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description="每日活动报告")
    ap.add_argument("--day", default=time.strftime("%Y-%m-%d"))
    ap.add_argument("--history-days", type=int, default=14)
    ap.add_argument("--print-only", action="store_true")
    args = ap.parse_args()

    os.makedirs(REPORTS, exist_ok=True)
    rows = load_day(args.day)
    s = day_stats(rows, args.day)
    hist = collect_history(args.history_days, args.day)
    base = habit_baseline(hist)
    alerts = detect(s, base)
    md = render(s, base, alerts, args.history_days)

    out = os.path.join(REPORTS, f"{args.day}.md")
    if not args.print_only:
        with open(out, "w", encoding="utf-8") as f:
            f.write(md)
        with open(os.path.join(REPORTS, f"{args.day}.json"), "w", encoding="utf-8") as f:
            json.dump({"stats": s, "baseline": base, "alerts": alerts}, f, ensure_ascii=False, indent=2)
    print(md)
    if not args.print_only:
        print(f"\n[已写入] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
