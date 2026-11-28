"""M3 异常分级的测试。

核心是**判定顺序**：不可信 → 只报设备；豁免 → 不判；应有活动缺失 → 上报；
最后才是偏离度。顺序错了就会把"传感器坏了"报成"人出事了"。
"""

from __future__ import annotations

import tempfile
import unittest
from datetime import date
from pathlib import Path

from watchman_life.anomaly import (
    CAPABILITY_NOTE,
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
)
from watchman_life.baseline import build_baseline
from watchman_life.pipeline import build_day, default_bedrooms
from watchman_life.replay import (
    DEFAULT_ROOMS,
    Segment,
    make_schedule,
    synthetic_day,
    synthetic_trajectories,
)

DAY = date(2026, 8, 1)


def _empty_day(d: date, rooms=DEFAULT_ROOMS):
    """一整天没有任何人（全是 absent，但数据流是健康的）。"""
    obs = synthetic_day(d, rooms=rooms, schedule=(), fps=0.1, blackout=None)
    return build_day(obs, d, expected_rooms=rooms)


def _night_gap_day(d: date):
    """凌晨 01:00–07:00 家里完全没人，其余时间正常。"""
    sched = (
        Segment("00:00", "01:00", "主卧"),
        Segment("07:00", "09:00", "客厅"),
        Segment("09:00", "21:00", "客厅"),
        Segment("21:00", "24:00", "主卧"),
    )
    obs = synthetic_day(d, schedule=sched, fps=0.1, blackout=None)
    return build_day(obs, d, expected_rooms=DEFAULT_ROOMS)


class TestAssessmentOrder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.beds = default_bedrooms(DEFAULT_ROOMS)
        cls.normal = synthetic_trajectories(DAY, 16, fps=0.1)
        cls.baseline = build_baseline(cls.normal, cls.beds)

    def test_unreliable_only_device(self):
        """不可信的日子只许报设备问题，不许对行为下结论。"""
        broken = build_day([], DAY, expected_rooms=DEFAULT_ROOMS)
        a = assess(broken, self.baseline)
        self.assertFalse(a.reliable)
        self.assertEqual([f.kind for f in a.findings], ["data"])
        self.assertLessEqual(a.level, 1)

    def test_exemption_suppresses(self):
        a = assess(
            self.normal[0],
            self.baseline,
            exemption=Exemption(day="2026-08-01", reason="住院"),
        )
        self.assertEqual(a.level, 0)
        self.assertEqual(a.exempt_reason, "住院")
        self.assertEqual([f.kind for f in a.findings], ["exempt"])

    def test_normal_day_is_quiet(self):
        a = assess(self.normal[5], self.baseline)
        self.assertEqual(a.level, 0, a.reasons())

    def test_empty_day_flags_no_presence(self):
        a = assess(_empty_day(DAY), self.baseline)
        kinds = [f.kind for f in a.findings]
        self.assertIn("no_presence", kinds)
        # 整天没人 ≠ 整天没离开卧室，不能同时报
        self.assertNotIn("no_out_of_bed", kinds)
        # 整天都没人时，"凌晨无人"是重复计数，不该再叠一条
        self.assertNotIn("emergency", kinds)
        self.assertFalse(a.emergency)
        self.assertEqual(a.level, 2)

    def test_bedridden_day_is_alert(self):
        trajs = synthetic_trajectories(DAY, 16, sick_days=(15,), fps=0.1)
        b = build_baseline(trajs[:15], self.beds)
        a = assess(trajs[15], b)
        self.assertEqual(a.level, 3)
        self.assertIn("no_out_of_bed", [f.kind for f in a.findings])

    def test_night_gap_triggers_emergency(self):
        a = assess(_night_gap_day(DAY), self.baseline)
        self.assertTrue(a.emergency)
        self.assertIn("emergency", [f.kind for f in a.findings])

    def test_longest_absence_measures_gap(self):
        t = _night_gap_day(DAY)
        gap_min = longest_absence_s(t, 0, 6) / 60.0
        self.assertAlmostEqual(gap_min, 300, delta=2)


class TestStreak(unittest.TestCase):
    """单日偶发不报，连续才升级。"""

    @classmethod
    def setUpClass(cls):
        cls.beds = default_bedrooms(DEFAULT_ROOMS)
        base = synthetic_trajectories(date(2026, 9, 1), 16, fps=0.1)
        cls.baseline = build_baseline(base, cls.beds)
        # 起床晚了 2 小时的异常日
        cls.late_day = synthetic_day(
            date(2026, 10, 1), schedule=make_schedule(490, 1300), fps=0.1
        )
        cls.late_traj = build_day(cls.late_day, date(2026, 10, 1), expected_rooms=DEFAULT_ROOMS)

    def _hist(self, n: int) -> list[DayAssessment]:
        return [
            DayAssessment(
                day=date(2026, 9, 20 + i),
                findings=[Finding(kind="deviate", metric="wake_min", label="起床", detail="", z=2.5)],
            )
            for i in range(n)
        ]

    def test_single_day_is_not_alert(self):
        a = assess(self.late_traj, self.baseline)
        self.assertLessEqual(a.level, 2)
        wake = [f for f in a.findings if f.metric == "wake_min"]
        self.assertTrue(wake)
        self.assertEqual(wake[0].streak, 1)

    def test_two_days_becomes_notice(self):
        a = assess(self.late_traj, self.baseline, history=self._hist(1))
        self.assertGreaterEqual(a.level, 2)
        wake = [f for f in a.findings if f.metric == "wake_min"][0]
        self.assertEqual(wake.streak, 2)

    def test_three_days_becomes_alert(self):
        a = assess(self.late_traj, self.baseline, history=self._hist(2))
        self.assertEqual(a.level, 3)
        wake = [f for f in a.findings if f.metric == "wake_min"][0]
        self.assertEqual(wake.streak, 3)

    def test_streak_breaks_on_quiet_day(self):
        hist = self._hist(1) + [
            DayAssessment(day=date(2026, 9, 25), findings=[])  # 中间一天正常 → 断链
        ]
        a = assess(self.late_traj, self.baseline, history=hist)
        wake = [f for f in a.findings if f.metric == "wake_min"][0]
        self.assertEqual(wake.streak, 1)


class TestExemptions(unittest.TestCase):
    def test_add_and_find(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "exemptions.json"
            add_exemption(path, "2026-11-21", "出门", tenant="family-001")
            items = load_exemptions(path)
            self.assertEqual(len(items), 1)
            self.assertIsNotNone(find_exemption(items, "2026-11-21", "family-001"))
            self.assertIsNone(find_exemption(items, "2026-11-21", "other"))

    def test_overwrite_same_day(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "exemptions.json"
            add_exemption(path, "2026-11-21", "出门")
            add_exemption(path, "2026-11-21", "住院")
            items = load_exemptions(path)
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0].reason, "住院")

    def test_bad_reason_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                add_exemption(Path(d) / "x.json", "2026-11-21", "随便编")

    def test_exempt_days_not_in_baseline(self):
        """确认过的日子不判异常，也不许回灌基线。"""
        beds = default_bedrooms(DEFAULT_ROOMS)
        trajs = synthetic_trajectories(DAY, 16, fps=0.1)
        keys = [t.day.isoformat() for t in trajs[:3]]
        b = build_baseline(trajs, beds, exempt_days=keys)
        self.assertEqual(b.days_exempt, sorted(keys))
        self.assertEqual(b.n_days, 13)
        self.assertTrue(any("家属已确认" in p for p in b.problems()))

    def test_series_applies_exemptions(self):
        beds = default_bedrooms(DEFAULT_ROOMS)
        trajs = synthetic_trajectories(DAY, 16, sick_days=(15,), fps=0.1)
        b = build_baseline(trajs[:15], beds)
        day = trajs[15].day.isoformat()
        out = assess_series(trajs[14:16], b, exemptions=[Exemption(day=day, reason="住院")])
        self.assertEqual(out[1].level, 0)
        self.assertEqual(out[1].exempt_reason, "住院")


class TestExportPayload(unittest.TestCase):
    """APP 状态包的字段名就是契约，改字段等于改接口。"""

    @classmethod
    def setUpClass(cls):
        from watchman_life.baseline import build_baseline as _bb

        cls.beds = default_bedrooms(DEFAULT_ROOMS)
        cls.normal = synthetic_trajectories(DAY, 16, fps=0.1)
        cls.baseline = _bb(cls.normal, cls.beds, tenant="family-001")

    def _payload(self, t, a, **kw):
        from watchman_life.export import build_payload

        return build_payload(t, a, baseline=self.baseline, **kw)

    def test_contract_keys(self):
        t = self.normal[0]
        p = self._payload(t, assess(t, self.baseline), person="爷爷")
        for key in (
            "version",
            "tenant",
            "person",
            "day",
            "presence",
            "judge",
            "routine",
            "band",
            "rooms",
            "data",
            "learning",
            "capability_note",
        ):
            self.assertIn(key, p)
        self.assertEqual(p["person"], "爷爷")
        self.assertEqual(p["tenant"], "family-001")
        self.assertTrue(p["learning"]["ready"])

    def test_presence_home_and_away(self):
        t = self.normal[0]
        self.assertEqual(self._payload(t, assess(t, self.baseline))["presence"]["state"], "home")
        empty = _empty_day(DAY)
        self.assertEqual(self._payload(empty, assess(empty, self.baseline))["presence"]["state"], "away")

    def test_unreliable_presence_unknown(self):
        broken = build_day([], DAY, expected_rooms=DEFAULT_ROOMS)
        p = self._payload(broken, assess(broken, self.baseline))
        self.assertEqual(p["presence"]["state"], "unknown")
        self.assertFalse(p["data"]["reliable"])
        self.assertTrue(p["data"]["problems"])

    def test_exempt_reason_surfaces_to_app(self):
        """APP 要靠这个字段把「正常」换成「已确认」。"""
        t = self.normal[0]
        a = assess(t, self.baseline, exemption=Exemption(day=t.day.isoformat(), reason="住院"))
        p = self._payload(t, a)
        self.assertEqual(p["judge"]["exempt_reason"], "住院")

    def test_band_empty_without_observations(self):
        t = self.normal[0]
        self.assertEqual(self._payload(t, assess(t, self.baseline))["band"], "")

    def test_band_length_with_observations(self):
        from watchman_life.export import build_payload
        from watchman_life.pipeline import build_day as _bd

        obs = synthetic_day(DAY, fps=0.1)
        t = _bd(obs, DAY, expected_rooms=DEFAULT_ROOMS)
        p = build_payload(t, assess(t, self.baseline), baseline=self.baseline, observations=obs)
        self.assertEqual(len(p["band"]), 24)


class TestRendering(unittest.TestCase):
    def test_capability_note_always_present(self):
        """不许把能力边界藏起来。"""
        a = DayAssessment(day=DAY, level=0)
        md = render_assessment(a)
        self.assertIn(CAPABILITY_NOTE, md)

    def test_emergency_rendered(self):
        a = DayAssessment(
            day=DAY,
            level=3,
            emergency=True,
            findings=[Finding(kind="emergency", label="凌晨无人", detail="x", severity=3)],
        )
        self.assertIn("急症", render_assessment(a))
        self.assertTrue(a.to_dict()["emergency"])


if __name__ == "__main__":
    unittest.main()
