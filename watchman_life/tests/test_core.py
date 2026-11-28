"""watchman_life 的核心不变量测试。

每条测试都对应一个真实会翻车的场景，而不是为了覆盖率凑数。
用标准库 unittest，树莓派上不装任何东西也能跑：

    python -m unittest discover -s watchman_life/tests -t .
"""

from __future__ import annotations

import unittest
from datetime import date, datetime, time, timedelta

from watchman_life.pipeline import (
    build_day,
    build_quality,
    build_sessions,
    classify_observation,
    classify_ratio,
    default_bedrooms,
    summarize,
)
from watchman_life.replay import DEFAULT_ROOMS, synthetic_day
from watchman_life.report import hourly_rooms, render

DAY = date(2026, 3, 10)


def mk(
    room: str,
    hh: int,
    mm: int,
    n: int,
    *,
    step_s: float = 10.0,
    day: date = DAY,
    ratio: float = 0.62,
    stream_ok: bool = True,
):
    """从 hh:mm 起，每 step_s 一条观测。"""
    t0 = datetime.combine(day, time(hh, mm))
    return [
        classify_observation(
            t0 + timedelta(seconds=i * step_s), room, ratio, stream_ok=stream_ok, conf=0.9
        )
        for i in range(n)
    ]


class TestTriState(unittest.TestCase):
    """红线 1：没数据 ≠ 没人。"""

    def test_blackout_never_absent(self):
        self.assertEqual(classify_ratio(None, stream_ok=False), "unknown")

    def test_stream_down_beats_looks_empty(self):
        # ratio 看着像空场（1.00），但流断了，绝不能判 absent
        self.assertEqual(classify_ratio(1.00, stream_ok=False), "unknown")

    def test_missing_ratio_is_unknown(self):
        self.assertEqual(classify_ratio(None), "unknown")
        self.assertEqual(classify_ratio(0.0), "unknown")

    def test_gate_both_directions(self):
        self.assertEqual(classify_ratio(0.62), "present")  # 遮挡主导
        self.assertEqual(classify_ratio(1.30), "present")  # 反射主导
        self.assertEqual(classify_ratio(1.00), "absent")
        self.assertEqual(classify_ratio(0.88), "absent")  # 边界含在空场
        self.assertEqual(classify_ratio(1.12), "absent")


class TestQuality(unittest.TestCase):
    def test_blackout_counted(self):
        obs = mk("主卧", 10, 0, 60) + mk("主卧", 11, 0, 60)
        q = build_quality(obs, "主卧")
        self.assertEqual(q.n_blackouts, 1)
        self.assertGreater(q.longest_blackout_s, 3000)
        self.assertLess(q.coverage, 1.0)

    def test_quality_is_per_room(self):
        obs = mk("主卧", 10, 0, 600) + mk("客厅", 10, 0, 60) + mk("客厅", 11, 0, 60)
        master = build_quality(obs, "主卧")
        living = build_quality(obs, "客厅")
        self.assertEqual(master.n_blackouts, 0)
        self.assertEqual(living.n_blackouts, 1)

    def test_missing_room_does_not_vanish(self):
        """整块板掉线的房间不能从统计里消失，否则覆盖率假性 100%。"""
        obs = mk("主卧", 0, 0, 8640, step_s=10.0)
        t = build_day(obs, DAY, expected_rooms=("主卧", "厨房"))
        self.assertIn("厨房", t.room_quality)
        self.assertEqual(t.room_quality["厨房"].n_observations, 0)
        self.assertFalse(t.is_reliable)
        self.assertTrue(any("厨房" in p for p in t.problems()))


class TestSessions(unittest.TestCase):
    def test_flicker_does_not_split(self):
        # 相邻 present 窗间隔 10s（< BRIDGE_GAP_S）→ 一段
        obs = mk("客厅", 9, 0, 60, step_s=10.0)
        self.assertEqual(len(build_sessions(obs)), 1)

    def test_long_gap_splits(self):
        obs = mk("客厅", 9, 0, 30, step_s=10.0) + mk("客厅", 9, 30, 30, step_s=10.0)
        self.assertEqual(len(build_sessions(obs)), 2)

    def test_absent_between_is_hole_not_break(self):
        # 5 秒步长，中间 2 个窗被判成无人 → 前后 present 间隔 15s，
        # 小于 BRIDGE_GAP_S(30s)，应视为同一段连续的"有人"里的洞
        obs = mk("客厅", 9, 0, 60, step_s=5.0)
        for i in (20, 21):
            obs[i] = classify_observation(obs[i].ts, "客厅", 1.00, conf=0.9)
        sessions = build_sessions(obs)
        self.assertEqual(len(sessions), 1)


class TestRoutine(unittest.TestCase):
    """红线 4：作息靠房间转移，不靠"第一次有人"。"""

    def setUp(self):
        self.obs = synthetic_day(DAY, seed=0)
        self.t = build_day(self.obs, DAY, expected_rooms=DEFAULT_ROOMS)
        self.beds = default_bedrooms(DEFAULT_ROOMS)

    def test_bedroom_detected(self):
        self.assertEqual(self.beds, {"主卧"})

    def test_out_of_bed(self):
        ob = self.t.out_of_bed(self.beds)
        self.assertIsNotNone(ob)
        self.assertEqual(f"{ob:%H:%M}", "06:10")

    def test_sleep_is_not_wakeup(self):
        """整夜睡在卧室也是一段"有人"，不能数成起夜。"""
        wake = self.t.night_wakeups(self.beds)
        self.assertEqual(len(wake), 1)
        self.assertEqual(wake[0].room, "卫生间")
        self.assertEqual(f"{wake[0].start:%H:%M}", "02:30")

    def test_no_bedroom_means_no_wakeup_claim(self):
        self.assertEqual(self.t.night_wakeups(set()), [])

    def test_to_bed(self):
        tb = self.t.to_bed(self.beds)
        self.assertIsNotNone(tb)
        self.assertEqual(f"{tb:%H:%M}", "21:40")


class TestUnion(unittest.TestCase):
    def test_active_is_union_not_sum(self):
        """两块板同时判有人时，不能把同一段时间数两遍。"""
        obs = mk("主卧", 10, 0, 360, step_s=10.0) + mk("客厅", 10, 0, 360, step_s=10.0)
        t = build_day(obs, DAY)
        self.assertEqual(len(t.sessions), 2)
        # 每段 3590s，求和会是 7180s；并集应约 3590s
        self.assertLess(t.active_s, 3700)
        self.assertGreater(t.active_s, 3500)


class TestReport(unittest.TestCase):
    def test_synthetic_report_renders(self):
        obs = synthetic_day(DAY, seed=0)
        t = build_day(obs, DAY, expected_rooms=DEFAULT_ROOMS)
        md = render(t, obs, bedrooms=default_bedrooms(DEFAULT_ROOMS), source="synthetic")
        self.assertIn("活动报告", md)
        self.assertIn("06:10", md)
        self.assertIn("数据来源", md)
        self.assertIn("合成数据", md)

    def test_unreliable_report_shows_banner(self):
        obs = mk("主卧", 10, 0, 600, step_s=10.0)  # 只覆盖 10:00-11:40
        t = build_day(obs, DAY, expected_rooms=("主卧",))
        md = render(t, obs, bedrooms={"主卧"}, source="device")
        self.assertIn("本日数据不足", md)
        self.assertFalse(t.is_reliable)

    def test_room_band_separates_no_data_from_empty(self):
        obs = mk("客厅", 10, 0, 6, step_s=10.0, ratio=1.00)  # 确认无人
        cells = hourly_rooms(obs, DAY)
        self.assertEqual(len(cells), 24)
        self.assertEqual(cells[10], "·")  # 有人数据且无人
        self.assertEqual(cells[5], " ")  # 没有数据

    def test_summary_contract(self):
        t = build_day(synthetic_day(DAY, seed=0), DAY, expected_rooms=DEFAULT_ROOMS)
        s = summarize(t, default_bedrooms(DEFAULT_ROOMS))
        for key in (
            "day",
            "reliable",
            "coverage",
            "out_of_bed",
            "to_bed",
            "per_room_minutes",
            "room_quality",
            "night_wakeups",
        ):
            self.assertIn(key, s)
        self.assertTrue(s["reliable"])
        self.assertEqual(s["out_of_bed"], "2026-03-10T06:10:00")


if __name__ == "__main__":
    unittest.main()
