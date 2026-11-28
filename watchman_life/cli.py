"""守望生活层 · 命令行入口。

    python -m watchman_life synth --date 2026-11-25 --out out/
    python -m watchman_life chain --day 2026-11-19 --room 主卧 --out out/
    python -m watchman_life check

``synth`` 验证管线（合成数据，报告会明确标注）；
``chain`` 用历史 chain.db 做代理重建，把真实数据的质量短板暴露出来；
``check`` 跑一组不变量自检——这些不变量就是本层的验收标准。
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

from .anomaly import (
    EXEMPT_REASONS,
    Exemption,
    add_exemption,
    assess,
    assess_series,
    load_exemptions,
    render_assessment,
)
from .baseline import HabitBaseline, build_baseline, metric_label, robust_stat
from .export import build_payload
from .gate import (
    Calibration,
    calibrate_empty,
    calibrate_subcarrier,
    check_stream,
    classify_with_calibration,
    classify_with_subcarrier,
)
from .pipeline import build_day, classify_ratio, default_bedrooms, summarize
from .replay import (
    DEFAULT_ROOMS,
    from_chain_db,
    synthetic_day,
    synthetic_series,
    synthetic_trajectories,
)
from .rooms import load_registry
from .report import render


def _fix_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass


def _write(out_dir: str, name: str, text: str) -> Path:
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    p = d / name
    p.write_text(text, encoding="utf-8")
    return p


def _emit(md_path: Path, summary: dict, out_dir: str) -> None:
    js = _write(
        out_dir, md_path.stem + ".json", json.dumps(summary, ensure_ascii=False, indent=2)
    )
    print(f"报告：{md_path}")
    print(f"摘要：{js}")
    print()
    print(json.dumps(summary, ensure_ascii=False, indent=2))


# ---------------------------------------------------------------- 子命令


def cmd_synth(args: argparse.Namespace) -> int:
    day = date.fromisoformat(args.date) if args.date else date.today()
    obs = synthetic_day(day, fps=args.fps, seed=args.seed)
    t = build_day(obs, day, expected_rooms=DEFAULT_ROOMS)
    bedrooms = default_bedrooms(DEFAULT_ROOMS)
    md = render(t, obs, bedrooms=bedrooms, source="synthetic")
    md_path = _write(args.out, f"daily-{day.isoformat()}-synth.md", md)
    _emit(md_path, summarize(t, bedrooms), args.out)
    return 0


def cmd_chain(args: argparse.Namespace) -> int:
    imp = from_chain_db(args.db, room=args.room, day=args.day)
    print(f"[chain] {imp.note}")
    if not imp.observations:
        print("[chain] 没有可用的观测数据")
        return 1

    day_s = args.day or imp.days[-1]
    day = date.fromisoformat(day_s)
    t = build_day(imp.observations, day, expected_rooms=imp.rooms)
    bedrooms = default_bedrooms(imp.rooms)
    md = render(t, imp.observations, bedrooms=bedrooms, source="chain_proxy")
    md_path = _write(args.out, f"daily-{day_s}-chain.md", md)
    print(f"[chain] 代理重建 {imp.n_total} 条窗，其中拒识 {imp.abstain_ratio:.1%}")
    _emit(md_path, summarize(t, bedrooms), args.out)
    return 0


def _parse_exempt(spec: str, tenant: str) -> list[Exemption]:
    """解析 ``2026-11-21:出门,2026-11-22:住院``。"""
    out: list[Exemption] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError(f"确认项格式应为 YYYY-MM-DD:原因，拿到 {part!r}")
        day, reason = (x.strip() for x in part.split(":", 1))
        if reason not in EXEMPT_REASONS:
            raise ValueError(
                f"未知的确认原因 {reason!r}（可选：{'、'.join(EXEMPT_REASONS)}）"
            )
        out.append(Exemption(day=day, reason=reason, tenant=tenant))
    return out


def _prepare(args: argparse.Namespace):
    """judge / export 共用：造数据 → 学基线 → 判定末尾几天。"""
    start = date.fromisoformat(args.start) if args.start else date.today() - timedelta(
        days=args.days
    )
    n_eval = max(1, args.eval_days)
    if n_eval >= args.days:
        raise ValueError("--eval-days 太大，没有留下学习用的天数")

    series = synthetic_series(
        start, args.days, sick_days=_parse_ints(args.sick), fps=args.fps
    )
    days_sorted = sorted(series)

    # 房间语义优先用注册表（真实部署）；没配就退回合成演示的房间集合
    rooms_arg = getattr(args, "rooms", None)
    if rooms_arg:
        reg = load_registry(rooms_arg)
        expected = reg.expected or list(DEFAULT_ROOMS)
        beds = set(reg.bedrooms) or default_bedrooms(DEFAULT_ROOMS)
    else:
        expected = list(DEFAULT_ROOMS)
        beds = default_bedrooms(DEFAULT_ROOMS)

    trajs = [build_day(series[d], d, expected_rooms=expected) for d in days_sorted]
    eval_days = days_sorted[-n_eval:]
    eval_obs = {d: series[d] for d in eval_days}
    del series

    eval_set = set(eval_days)
    learn = [t for t in trajs if t.day not in eval_set]
    judged = sorted((t for t in trajs if t.day in eval_set), key=lambda x: x.day)

    b = build_baseline(learn, beds, tenant=args.tenant)

    exempts = _parse_exempt(getattr(args, "exempt", ""), args.tenant)
    ef = getattr(args, "exempt_file", None)
    if ef:
        exempts += load_exemptions(ef)

    results = (
        assess_series(judged, b, exemptions=exempts, tenant=args.tenant)
        if b.ready
        else []
    )
    return b, beds, judged, eval_obs, results


def cmd_judge(args: argparse.Namespace) -> int:
    try:
        b, beds, judged, eval_obs, results = _prepare(args)
    except ValueError as e:
        print(f"参数错误：{e}", file=sys.stderr)
        return 2

    print(f"学习 {b.n_days} 天 → {b.progress_text()}，ready={b.ready}")
    if not b.ready:
        print("⏳ 学习期未满，按设计不判异常。加长 --days 再试。")
        return 0

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for a, t in zip(results, judged):
        flag = "（急症）" if a.emergency else ""
        print(f"\n=== {a.day} → {a.level_label}{flag} ===")
        print(render_assessment(a))

        md = render(
            t,
            eval_obs.get(t.day, []),
            bedrooms=beds,
            source="synthetic",
            assessment=a,
        )
        p = _write(args.out, f"daily-{t.day.isoformat()}-judged.md", md)
        print(f"报告：{p}")

    p = out / "assessment.json"
    p.write_text(
        json.dumps([a.to_dict() for a in results], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"摘要：{p}")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    """产出 PWA 家属端要读的状态包。"""
    try:
        b, beds, judged, eval_obs, results = _prepare(args)
    except ValueError as e:
        print(f"参数错误：{e}", file=sys.stderr)
        return 2

    print(f"学习 {b.n_days} 天 → {b.progress_text()}，ready={b.ready}")
    if not b.ready or not results:
        print("⏳ 学习期未满，按设计不判异常。加长 --days 再试。")
        return 0

    a = results[-1]
    t = judged[-1]
    payload = build_payload(
        t,
        a,
        baseline=b,
        observations=eval_obs.get(t.day, []),
        person=args.person,
        tenant=args.tenant,
        source="synthetic",
    )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    p = out / "state.json"
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    md = render(
        t, eval_obs.get(t.day, []), bedrooms=beds, source="synthetic", assessment=a
    )
    md_path = _write(str(out), f"daily-{t.day.isoformat()}.md", md)

    print(f"判定：{a.level_label}{'（急症）' if a.emergency else ''}")
    print(f"状态包：{p}")
    print(f"日报告：{md_path}")
    print(f"\nAPP 打开：{out / 'index.html'}（或把 app/life 目录挂到静态服务器）")
    return 0


def cmd_exempt(args: argparse.Namespace) -> int:
    ex = add_exemption(args.file, args.day, args.reason, args.tenant)
    all_items = load_exemptions(args.file)
    print(f"已记录：{ex.day} → {ex.reason}（{ex.tenant or '默认租户'}）")
    print(f"当前共 {len(all_items)} 条确认；这些日子不判异常，也不计入习惯基线")
    print(f"文件：{args.file}")
    return 0


def cmd_probe(args: argparse.Namespace) -> int:
    from .probe import render_report, run_probe

    rep = run_probe(
        args.raw, prefix=args.prefix, win=args.win, dev_thr=args.dev_thr
    )
    print(render_report(rep))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    p = out / "probe.json"
    p.write_text(
        json.dumps(rep.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"输出：{p}")
    return 0 if rep.classes else 2


def cmd_serve(args: argparse.Namespace) -> int:
    from .server import serve

    serve(
        app_dir=args.app_dir,
        exempt_file=args.exempt_file,
        rooms_path=args.rooms,
        host=args.host,
        port=args.port,
        verbose=args.verbose,
    )
    return 0


# ---------------------------------------------------------------- 自检

def _read_amps(path: str) -> list[float]:
    """读一列空场幅度。支持逗号/空白/换行分隔。"""
    text = Path(path).read_text(encoding="utf-8")
    for ch in (",", "\t", "\r", "\n"):
        text = text.replace(ch, " ")
    return [float(x) for x in text.split() if x]


def _demo_amps(n: int = 40, base: float = 9.0, spread: float = 0.02) -> list[float]:
    """造一段安静空场（±2%），用于演示校准流程。"""
    return [base * (1 + spread if i % 2 else 1 - spread) for i in range(n)]


def cmd_calibrate(args: argparse.Namespace) -> int:
    if args.csv:
        amps = _read_amps(args.csv)
        src = f"文件 {args.csv}"
    else:
        amps = _demo_amps()
        src = "内置演示空场（±2%，非真实数据）"

    try:
        cal = calibrate_empty(amps, room=args.room)
    except ValueError as e:
        print(f"标定失败：{e}", file=sys.stderr)
        return 2

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"calibration-{args.room or 'room'}.json"
    p.write_text(json.dumps(cal.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    h = check_stream(
        [(datetime(2026, 1, 1) + timedelta(seconds=i * 2.5), a) for i, a in enumerate(amps)]
    )
    print(f"空场来源：{src}")
    print(f"  窗数 {cal.n_windows}，基线振幅 {cal.baseline_amp:.4f}")
    print(f"  存在判定区间：ratio ∈ [{cal.lo:.4f}, {cal.hi:.4f}] 为「无人」")
    print(f"  说明：{cal.note}")
    if not h.ok:
        print(f"  ⚠️ 该空场本身未通过健康闸门：{h.reasons}")
    print(f"输出：{p}")
    return 0


def _parse_ints(s: str) -> tuple[int, ...]:
    return tuple(int(x) for x in s.replace("，", ",").split(",") if x.strip())


def cmd_learn(args: argparse.Namespace) -> int:
    start = date.fromisoformat(args.start) if args.start else date.today() - timedelta(
        days=args.days
    )
    trajs = synthetic_trajectories(
        start, args.days, sick_days=_parse_ints(args.sick), fps=args.fps
    )
    beds = default_bedrooms(DEFAULT_ROOMS)
    b = build_baseline(trajs, beds, tenant=args.tenant)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    p = b.save(out / "baseline.json")

    print(f"学习 {args.days} 天（{start} 起），可信 {b.n_days} 天，跳过 {len(b.days_skipped)} 天")
    print(f"状态：{'✅ 可判异常' if b.ready else '⏳ 学习期内，不判异常'} — {b.progress_text()}")
    print()
    if b.metrics:
        print(f"  {'指标':16s} {'样本':>4s} {'中位数':>9s} {'MAD':>7s} {'尺度':>7s}  容忍带(±2σ)")
        for k, v in sorted(b.metrics.items()):
            lo, hi = v.ok_range(2.0)
            print(
                f"  {metric_label(k):16s} {v.n:4d} {v.median:9.2f} {v.mad:7.2f}"
                f" {v.effective_sigma:7.2f}  [{lo:.1f}, {hi:.1f}]"
            )
    for prob in b.problems():
        print(f"  ⚠️ {prob}")
    print()
    print(f"输出：{p}")
    return 0


def _check() -> list[tuple[str, bool, str]]:
    """本层的验收标准。每条都对应一个真实会翻车的场景。"""
    R: list[tuple[str, bool, str]] = []

    def add(name: str, ok: bool, detail: str = "") -> None:
        R.append((name, bool(ok), detail))

    # --- 红线 1：断流绝不落 absent
    add("断流 → unknown（不得落 absent）", classify_ratio(None, stream_ok=False) == "unknown")
    add(
        "断流但 ratio 看似空场 → 仍 unknown",
        classify_ratio(1.00, stream_ok=False) == "unknown",
    )

    # --- 幅度闸门双向
    add("遮挡 ratio=0.62 → present", classify_ratio(0.62) == "present")
    add("反射 ratio=1.30 → present", classify_ratio(1.30) == "present")
    add("空场 ratio=1.00 → absent", classify_ratio(1.00) == "absent")

    # --- 合成日端到端
    d = date(2026, 11, 25)
    obs = synthetic_day(d, seed=0)
    t = build_day(obs, d, expected_rooms=DEFAULT_ROOMS)
    beds = default_bedrooms(DEFAULT_ROOMS)

    ob = t.out_of_bed(beds)
    add("合成日 06:10 离开卧室", ob is not None and f"{ob:%H:%M}" == "06:10", f"got={ob}")

    earliest = min(t.sessions, key=lambda s: s.start)
    add(
        "夜里在卧室有人（睡眠段 00:00 起）",
        earliest.start.hour == 0 and earliest.room in beds,
        f"got={earliest.room}@{earliest.start:%H:%M}",
    )

    wake = t.night_wakeups(beds)
    add("夜间起夜 1 次（睡觉不算起夜）", len(wake) == 1, f"got={len(wake)}: {[s.room for s in wake]}")

    # --- 质量必须按房间独立
    lq = t.room_quality.get("客厅")
    add(
        "客厅断流被单独计入（15 分钟）",
        lq is not None and lq.longest_blackout_s >= 14 * 60,
        f"got={lq.longest_blackout_s if lq else None}",
    )
    mq = t.room_quality.get("主卧")
    add(
        "主卧未受客厅断流牵连",
        mq is not None and mq.n_blackouts == 0,
        f"got={mq.n_blackouts if mq else None}",
    )
    add("合成日整体可信", t.is_reliable, f"cov={t.coverage:.3f} problems={t.problems()}")

    # --- 整间屋没数据不能从统计里消失
    t2 = build_day(obs, d, expected_rooms=(*DEFAULT_ROOMS, "厨房"))
    add("缺失房间「厨房」→ 当天不可信", not t2.is_reliable, f"cov={t2.coverage:.3f}")
    add(
        "缺失房间「厨房」被点名",
        any("厨房" in p for p in t2.problems()),
        f"problems={t2.problems()}",
    )

    # --- M1：健康闸门
    add("空流不通过闸门", not check_stream([]).ok)
    frozen = [
        (datetime(2026, 1, 1, 10, 0) + timedelta(seconds=i * 2.5), 9.0) for i in range(50)
    ]
    add("幅度恒定 → 判卡死", not check_stream(frozen).ok)
    add("正常流通过闸门", check_stream(_fake_stream(200)).ok)

    # --- M1：现场校准（只放宽，不收紧）
    quiet = calibrate_empty(_demo_amps(40, spread=0.001), room="t")
    add("空场极稳 → 判定区间不收紧", abs(quiet.hi - 1.12) < 1e-9, f"hi={quiet.hi:.4f}")
    noisy = calibrate_empty(_demo_amps(40, spread=0.20), room="t")
    add("空场噪声大 → 判定区间放宽", noisy.hi > 1.12, f"hi={noisy.hi:.4f}")

    # --- 红线 1 的第二道口：有标定也不能绕过闸门
    add(
        "有标定但断流 → 仍 unknown",
        classify_with_calibration(None, quiet, stream_ok=False) == "unknown",
    )

    # --- 逐子载波判据：安静空场可用，噪声空场必须自己停用
    quiet_wins = [[5.0 + i for i in range(8)] for _ in range(40)]
    sub_ok = calibrate_subcarrier(quiet_wins, room="t")
    add("空场安静 → 逐子载波判据可用", sub_ok.usable, sub_ok.note)

    noisy_wins = [
        [(5.0 + i) * (1.5 if k % 2 else 0.5) for i in range(8)] for k in range(40)
    ]
    sub_bad = calibrate_subcarrier(noisy_wins, room="p2")
    add("空场噪声大 → 判据自动停用", not sub_bad.usable, sub_bad.note)
    add(
        "判据停用时组合结果等于幅度比",
        classify_with_subcarrier(1.00, None, [1e3] * 8, sub_bad) == "absent",
    )

    # --- M2：稳健基线
    s0 = robust_stat("wake_min", [370.0] * 14)
    add("MAD=0 时 z 仍有界（不发散）", abs(s0.z(400)) < 10, f"z={s0.z(400):.1f}")

    def _baseline(n: int) -> HabitBaseline:
        return HabitBaseline(
            tenant="", min_days=14, bedrooms=[], rooms=[], days_used=[f"d{i}" for i in range(n)]
        )

    add("13 天 → 学习期未满，不判异常", not _baseline(13).ready)
    add("14 天 → 基线可用", _baseline(14).ready)

    # --- 房间注册表
    reg = load_registry(None)
    add(
        "房间注册表可读且有卧室",
        bool(reg.rooms) and bool(reg.bedrooms),
        f"rooms={reg.names} bedrooms={reg.bedrooms}",
    )

    # --- M3：判定顺序
    # 数据不可信的那天，只许报设备，不许报行为
    broken = build_day([], d, expected_rooms=DEFAULT_ROOMS)
    a_broken = assess(broken, _baseline(14))
    add(
        "数据不可信 → 只报设备，不判行为",
        not a_broken.reliable and [f.kind for f in a_broken.findings] == ["data"],
        f"kinds={[f.kind for f in a_broken.findings]}",
    )
    add("数据不可信 → 等级不超「观察」", a_broken.level <= 1, f"level={a_broken.level}")

    # 病倒那天要报到「上报」级
    trajs = synthetic_trajectories(d, 15, sick_days=(14,), fps=0.1)
    base_ok = build_baseline(trajs[:14], beds)
    a_sick = assess(trajs[14], base_ok)
    add(
        "没起床 → 上报级",
        a_sick.level == 3 and any(f.kind == "no_out_of_bed" for f in a_sick.findings),
        f"level={a_sick.level} kinds={[f.kind for f in a_sick.findings]}",
    )

    # 正常日不许报警
    a_norm = assess(trajs[3], base_ok)
    add("正常日 → 正常级", a_norm.level == 0, f"level={a_norm.level} {a_norm.reasons()}")

    # 家属确认后当天不判
    a_ex = assess(
        trajs[14],
        base_ok,
        exemption=Exemption(day=trajs[14].day.isoformat(), reason="住院"),
    )
    add("家属确认后 → 不判异常", a_ex.level == 0 and a_ex.exempt_reason == "住院")

    return R


def _fake_stream(n: int) -> list[tuple[datetime, float]]:
    """一段健康流：2.5 秒一窗，幅度有微小抖动。"""
    t0 = datetime(2026, 1, 1, 10, 0)
    return [(t0 + timedelta(seconds=i * 2.5), 9.0 + 0.02 * (i % 3)) for i in range(n)]


def cmd_check(_args: argparse.Namespace) -> int:
    results = _check()
    bad = 0
    for name, ok, detail in results:
        suffix = f"   [{detail}]" if detail and not ok else ""
        print(f"  {'PASS' if ok else 'FAIL'}  {name}{suffix}")
        bad += 0 if ok else 1
    print()
    print(f"{len(results) - bad}/{len(results)} 通过")
    return 0 if bad == 0 else 1


# ---------------------------------------------------------------- 入口


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="watchman_life", description="守望生活层：事件 → 轨迹 → 日报告"
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("synth", help="合成一天并出报告（验证管线，非真实数据）")
    s.add_argument("--date", default=None, help="YYYY-MM-DD，默认今天")
    s.add_argument("--out", default="out")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--fps", type=float, default=0.4)
    s.set_defaults(func=cmd_synth)

    c = sub.add_parser("chain", help="从 chain.db 代理重建并出报告")
    c.add_argument("--db", default=str(Path("watchman_seed") / "data" / "chain.db"))
    c.add_argument("--day", default=None, help="YYYY-MM-DD，默认取最后一天")
    c.add_argument("--room", default="主卧", help="这串事件所属房间（chain 不存房间）")
    c.add_argument("--out", default="out")
    c.set_defaults(func=cmd_chain)

    k = sub.add_parser("check", help="不变量自检")
    k.set_defaults(func=cmd_check)

    cal = sub.add_parser("calibrate", help="空场标定：算这间屋的振幅基线与存在判定区间")
    cal.add_argument("--room", default="主卧")
    cal.add_argument("--csv", default=None, help="一列空场幅度（逗号/空白/换行分隔）")
    cal.add_argument("--out", default="out")
    cal.set_defaults(func=cmd_calibrate)

    ln = sub.add_parser("learn", help="多天轨迹 → 作息基线（合成数据演示）")
    ln.add_argument("--days", type=int, default=21)
    ln.add_argument("--start", default=None, help="YYYY-MM-DD，默认从今天往回推")
    ln.add_argument("--sick", default="", help="「没起床」日的序号，逗号分隔，如 20")
    ln.add_argument("--tenant", default="family-001")
    ln.add_argument("--fps", type=float, default=0.1)
    ln.add_argument("--out", default="out")
    ln.set_defaults(func=cmd_learn)

    j = sub.add_parser("judge", help="学 N 天 → 判定之后的日子（异常分级）")
    j.add_argument("--days", type=int, default=21)
    j.add_argument("--start", default=None, help="YYYY-MM-DD，默认从今天往回推")
    j.add_argument("--sick", default="", help="「没起床」日序号，逗号分隔，如 20")
    j.add_argument("--eval-days", type=int, default=1, help="最后几天参与判定")
    j.add_argument("--exempt", default="", help="家属确认，如 2026-11-21:出门")
    j.add_argument("--exempt-file", default=str(Path("out") / "exemptions.json"))
    j.add_argument("--rooms", default=None, help="房间注册表；默认按合成演示房间")
    j.add_argument("--tenant", default="family-001")
    j.add_argument("--fps", type=float, default=0.1)
    j.add_argument("--out", default="out")
    j.set_defaults(func=cmd_judge)

    ex = sub.add_parser("exempt", help="记录家属一键确认（当天不判、不进基线）")
    ex.add_argument("--day", required=True, help="YYYY-MM-DD")
    ex.add_argument("--reason", required=True, choices=list(EXEMPT_REASONS))
    ex.add_argument("--tenant", default="family-001")
    ex.add_argument("--file", default="out/exemptions.json")
    ex.set_defaults(func=cmd_exempt)

    ep = sub.add_parser("export", help="产出 PWA 家属端状态包（state.json + 日报告）")
    ep.add_argument("--days", type=int, default=21)
    ep.add_argument("--start", default=None, help="YYYY-MM-DD，默认从今天往回推")
    ep.add_argument("--sick", default="", help="「没起床」日序号，逗号分隔，如 20")
    ep.add_argument("--eval-days", type=int, default=1, help="最后几天参与判定")
    ep.add_argument("--exempt", default="", help="家属确认，如 2026-11-21:出门")
    ep.add_argument("--exempt-file", default=str(Path("out") / "exemptions.json"))
    ep.add_argument("--rooms", default=None, help="房间注册表；默认按合成演示房间")
    ep.add_argument("--tenant", default="family-001")
    ep.add_argument("--person", default="爷爷")
    ep.add_argument("--fps", type=float, default=0.1)
    ep.add_argument("--out", default=str(Path("app") / "life"))
    ep.set_defaults(func=cmd_export)

    sv = sub.add_parser("serve", help="本地服务：家属端页面 + 最小 API（纯标准库）")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8791)
    sv.add_argument("--app-dir", default=str(Path("app") / "life"))
    sv.add_argument("--exempt-file", default=str(Path("out") / "exemptions.json"))
    sv.add_argument("--rooms", default=None, help="房间注册表路径，默认 watchman_seed/rooms.json")
    sv.add_argument("--verbose", action="store_true")
    sv.set_defaults(func=cmd_serve)

    pr = sub.add_parser("probe", help="在真实录制上评测「有人无人」判据")
    pr.add_argument("--raw", default=str(Path("csi_firmware") / "tools" / "raw"))
    pr.add_argument("--prefix", default="p1", help="录制前缀，如 p1 / p2")
    pr.add_argument("--win", type=int, default=200, help="每窗帧数（200 帧 @100Hz = 2 秒）")
    pr.add_argument("--dev-thr", type=float, default=0.15, help="逐子载波偏离阈值")
    pr.add_argument("--out", default="out")
    pr.set_defaults(func=cmd_probe)
    return p


def main(argv: list[str] | None = None) -> int:
    _fix_stdout()
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
