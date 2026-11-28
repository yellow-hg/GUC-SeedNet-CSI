"""M1 健康闸门 / 现场校准，M2 稳健基线的测试。

    python -m unittest discover -s watchman_life/tests -t .
"""

from __future__ import annotations

import unittest
from datetime import date, datetime, timedelta

from watchman_life.baseline import (
    MIN_BASELINE_DAYS,
    build_baseline,
    day_metrics,
    metric_label,
    robust_stat,
)
from watchman_life.gate import (
    MIN_FRAC_CUT,
    Calibration,
    SubcarrierBaseline,
    calibrate_empty,
    calibrate_subcarrier,
    check_stream,
    classify_with_calibration,
    classify_with_subcarrier,
)
from watchman_life.pipeline import default_bedrooms
from watchman_life.replay import (
    DEFAULT_ROOMS,
    make_schedule,
    make_sick_schedule,
    synthetic_trajectories,
)

T0 = datetime(2026, 5, 1, 10, 0, 0)


def stream(n: int, *, step_s: float = 2.5, amp: float = 9.0, jitter: float = 0.0):
    """造一段 (时间戳, 幅度) 序列。"""
    return [
        (T0 + timedelta(seconds=i * step_s), amp + (jitter if i % 2 else 0.0))
        for i in range(n)
    ]


# ---------------------------------------------------------------- 闸门


class TestStreamGate(unittest.TestCase):
    def test_healthy_stream_passes(self):
        h = check_stream(stream(200, jitter=0.05))
        self.assertTrue(h.ok, h.reasons)
        self.assertGreater(h.arrival_ratio, 0.9)

    def test_empty_stream_fails(self):
        h = check_stream([])
        self.assertFalse(h.ok)
        self.assertTrue(h.reasons)

    def test_low_arrival_fails(self):
        # 200 个窗，但时间跨度远超应有长度 → 到点率极低
        s = [(T0 + timedelta(seconds=i * 60), 9.0) for i in range(200)]
        h = check_stream(s, expected_step_s=2.5)
        self.assertFalse(h.ok)
        self.assertTrue(any("到点率" in r for r in h.reasons), h.reasons)

    def test_frozen_amplitude_fails(self):
        h = check_stream(stream(100, jitter=0.0))
        self.assertFalse(h.ok)
        self.assertTrue(any("恒定" in r for r in h.reasons), h.reasons)

    def test_out_of_range_amplitude_fails(self):
        s = stream(100, jitter=0.05)
        s[10] = (s[10][0], 0.0)
        h = check_stream(s)
        self.assertFalse(h.ok)
        self.assertTrue(any("合法区间" in r for r in h.reasons), h.reasons)

    def test_few_windows_not_judged_frozen(self):
        # 窗数太少时不下"卡死"结论，避免误杀刚启动的流
        h = check_stream(stream(3))
        self.assertTrue(h.ok, h.reasons)


# ---------------------------------------------------------------- 校准


class TestCalibration(unittest.TestCase):
    def test_too_few_windows_raises(self):
        with self.assertRaises(ValueError):
            calibrate_empty([9.0] * 5)

    def test_quiet_room_keeps_default_width(self):
        # 空场极稳（±0.1%）→ 不得收紧，保持已验证的 0.12 半宽
        amps = [9.0 + (0.01 if i % 2 else -0.01) for i in range(50)]
        cal = calibrate_empty(amps, room="主卧")
        self.assertAlmostEqual(cal.hi - 1.0, 0.12, places=3)
        self.assertAlmostEqual(1.0 - cal.lo, 0.12, places=3)
        self.assertIn("未收紧", cal.note)

    def test_noisy_room_widens_band(self):
        # 空场本身抖 15% → 必须放宽，否则空场会被判成"一直有人"
        amps = [9.0 * (1.15 if i % 2 else 0.85) for i in range(50)]
        cal = calibrate_empty(amps, room="客厅")
        self.assertGreater(cal.hi - 1.0, 0.12)
        self.assertGreater(1.0 - cal.lo, 0.12)
        self.assertIn("放宽", cal.note)

    def test_band_is_symmetric(self):
        amps = [9.0 * (1.05 if i % 2 else 0.95) for i in range(40)]
        cal = calibrate_empty(amps)
        self.assertAlmostEqual(cal.hi - 1.0, 1.0 - cal.lo, places=6)

    def test_invalid_amplitudes_raise(self):
        with self.assertRaises(ValueError):
            calibrate_empty([9.0] * 30 + [0.0])

    def test_roundtrip(self):
        cal = calibrate_empty([9.0 * (1.02 if i % 2 else 0.98) for i in range(40)], room="卫生间")
        again = Calibration.from_dict(cal.to_dict())
        self.assertEqual(again.room, cal.room)
        self.assertAlmostEqual(again.lo, cal.lo, places=6)
        self.assertAlmostEqual(again.baseline_amp, cal.baseline_amp, places=6)

    def test_classify_with_calibration_respects_unknown(self):
        cal = calibrate_empty([9.0 * (1.02 if i % 2 else 0.98) for i in range(40)])
        # 红线：闸门没过时，有标定也必须 unknown
        self.assertEqual(classify_with_calibration(None, cal, stream_ok=False), "unknown")

    def test_classify_without_calibration_uses_default(self):
        self.assertEqual(classify_with_calibration(1.00, None), "absent")
        self.assertEqual(classify_with_calibration(1.5, None), "present")


# ---------------------------------------------------------------- 稳健统计


class TestRobustStat(unittest.TestCase):
    def test_median_and_mad(self):
        # 偏差 = [10, 5, 0, 5, 10]，偏差的中位数 = 5
        s = robust_stat("wake_min", [360, 365, 370, 375, 380])
        self.assertEqual(s.median, 370)
        self.assertEqual(s.mad, 5)
        self.assertAlmostEqual(s.sigma, 1.4826 * 5, places=4)

    def test_zero_mad_uses_floor(self):
        """起床时刻十天都一模一样时 MAD=0，z 必须仍有界。"""
        s = robust_stat("wake_min", [370.0] * 10)
        self.assertEqual(s.mad, 0.0)
        self.assertEqual(s.effective_sigma, s.sigma_floor)
        self.assertTrue(abs(s.z(370)) < 1e-9)
        self.assertLess(abs(s.z(390)), 10)  # 有界，不会发散

    def test_z_is_signed(self):
        s = robust_stat("wake_min", [360, 370, 380])
        self.assertLess(s.z(340), 0)
        self.assertGreater(s.z(400), 0)

    def test_metric_label(self):
        self.assertEqual(metric_label("wake_min"), "起床时间")
        self.assertEqual(metric_label("room_min:客厅"), "客厅停留时长")

    def test_empty_values_raise(self):
        with self.assertRaises(ValueError):
            robust_stat("wake_min", [])


# ---------------------------------------------------------------- 基线


class TestBaseline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.beds = default_bedrooms(DEFAULT_ROOMS)
        cls.trajs = synthetic_trajectories(
            date(2026, 5, 1), 21, sick_days=(20,), fps=0.1
        )
        cls.normal = cls.trajs[:20]
        cls.sick = cls.trajs[20]

    def test_all_days_reliable(self):
        self.assertTrue(all(t.is_reliable for t in self.trajs))

    def test_baseline_ready_after_min_days(self):
        b = build_baseline(self.normal, self.beds)
        self.assertTrue(b.ready)
        self.assertEqual(b.n_days, 20)
        self.assertIn("wake_min", b.metrics)

    def test_not_ready_before_min_days(self):
        b = build_baseline(self.normal[: MIN_BASELINE_DAYS - 4], self.beds)
        self.assertFalse(b.ready)
        self.assertEqual(b.remaining_days, 4)
        self.assertTrue(any("学习进度" in p for p in b.problems()))

    def test_unreliable_days_excluded(self):
        """残缺日不许进基线，也不许被当成 0。"""
        from watchman_life.pipeline import build_day

        bad = self.trajs[0]
        # 空观测 = 当天零数据，必然不可信
        thin = build_day([], bad.day, expected_rooms=DEFAULT_ROOMS)
        b = build_baseline([thin] + self.normal[:5], self.beds)
        self.assertIn(bad.day.isoformat(), b.days_skipped)
        self.assertEqual(b.n_days, 5)

    def test_missing_bedroom_means_no_wake_metric(self):
        b = build_baseline(self.normal[:5], set())
        self.assertNotIn("wake_min", b.metrics)
        self.assertTrue(any("卧室" in p for p in b.problems()))

    def test_sick_day_has_no_wake_time(self):
        m = day_metrics(self.sick, self.beds)
        self.assertIsNone(m["wake_min"])
        self.assertIsNone(m["bed_min"])

    def test_normal_day_has_wake_time_near_0610(self):
        m = day_metrics(self.normal[0], self.beds)
        self.assertIsNotNone(m["wake_min"])
        self.assertLess(abs(m["wake_min"] - 370), 30)

    def test_sick_day_bedroom_dwell_is_extreme(self):
        b = build_baseline(self.normal, self.beds)
        stat = b.metrics["room_min:主卧"]
        m = day_metrics(self.sick, self.beds)
        self.assertGreater(stat.z(m["room_min:主卧"]), 10)

    def test_normal_day_stays_within_tolerance(self):
        b = build_baseline(self.normal, self.beds)
        m = day_metrics(self.normal[3], self.beds)
        for key in ("wake_min", "bed_min", "active_min"):
            stat = b.metrics.get(key)
            if stat and m[key] is not None:
                self.assertLess(abs(stat.z(m[key])), 4, f"{key} 正常日偏离过大")

    def test_save_load_roundtrip(self):
        import tempfile
        from pathlib import Path

        b = build_baseline(self.normal, self.beds, tenant="family-001")
        with tempfile.TemporaryDirectory() as d:
            p = b.save(Path(d) / "baseline.json")
            again = type(b).load(p)
        self.assertTrue(again.ready)
        self.assertEqual(again.tenant, "family-001")
        self.assertEqual(set(again.metrics), set(b.metrics))
        self.assertAlmostEqual(
            again.metrics["wake_min"].median, b.metrics["wake_min"].median, places=4
        )

    def test_clean_series_is_not_trimmed(self):
        """作息规整的序列不许误剔真实日。"""
        b = build_baseline(self.normal, self.beds)
        self.assertEqual(b.days_outlier, [])

    def test_sick_days_trimmed_from_baseline(self):
        """病倒那天数据是可信的，但它不该被学成正常作息。"""
        trajs = synthetic_trajectories(
            date(2026, 6, 1), 21, sick_days=(18, 19, 20), fps=0.1
        )
        b = build_baseline(trajs, self.beds)
        self.assertGreaterEqual(len(b.days_outlier), 1)
        self.assertLessEqual(len(b.days_outlier), 3)
        self.assertEqual(b.n_days, 21 - len(b.days_outlier))
        self.assertTrue(any("疑似异常日" in p for p in b.problems()))

    def test_trim_never_drops_below_min_days(self):
        """剔除不能把天数剔到门槛以下。"""
        trajs = synthetic_trajectories(
            date(2026, 7, 1), 15, sick_days=(12, 13, 14), fps=0.1
        )
        b = build_baseline(trajs, self.beds)
        # 15 天里最多剔到只剩 14 天（min_days），不会剔更多
        self.assertGreaterEqual(b.n_days, min(14, 15))
        self.assertLessEqual(b.n_days, 15)


# ---------------------------------------------------------------- 作息表


class TestScheduleFactory(unittest.TestCase):
    def test_default_reproduces_known_day(self):
        sched = make_schedule(370, 1300)
        first = sched[3]
        self.assertEqual((first.start, first.end, first.room), ("06:10", "06:18", "卫生间"))
        self.assertEqual(sched[-1].start, "21:40")

    def test_jittered_schedule_is_monotonic(self):
        for wake in (355, 370, 385):
            for bed in (1280, 1300, 1320):
                sched = make_schedule(wake, bed)
                hours = [
                    int(s.start.split(":")[0]) * 60 + int(s.start.split(":")[1])
                    for s in sched
                ]
                self.assertEqual(hours, sorted(hours), f"wake={wake} bed={bed}")

    def test_rejects_impossible_day(self):
        with self.assertRaises(ValueError):
            make_schedule(370, 500)  # 白天只有 2 小时
        with self.assertRaises(ValueError):
            make_schedule(100, 1300)  # 起床早于夜间起夜段

    def test_sick_schedule_is_all_bedroom(self):
        sched = make_sick_schedule()
        self.assertEqual(len(sched), 1)
        self.assertEqual(sched[0].room, "主卧")
        self.assertEqual(sched[0].start, "00:00")


class TestSubcarrierCriterion(unittest.TestCase):
    """逐子载波判据：p1 上把走动检出从 72% 拉到 97%，但 p2 上必须自己停用。"""

    N_SUB = 8

    def _empty(self, n=40, dead_idx=0):
        wins = []
        for k in range(n):
            w = [float(5 + i) for i in range(self.N_SUB)]
            if dead_idx is not None:
                w[dead_idx] = 0.0  # 恒零保护带
            w[1] += 0.01 if k % 2 else -0.01  # 极小自然抖动
            wins.append(w)
        return wins

    def _person(self, base_window, frac=0.5, scale=1.4):
        w = list(base_window)
        n = int((self.N_SUB - 1) * frac)
        for i in range(1, 1 + n):
            w[i] *= scale
        return w

    def test_dead_subcarrier_excluded(self):
        cal = calibrate_subcarrier(self._empty(), room="t")
        self.assertNotIn(0, cal.active)
        self.assertEqual(cal.n_active, self.N_SUB - 1)

    def test_usable_on_quiet_empty(self):
        cal = calibrate_subcarrier(self._empty(), room="t")
        self.assertTrue(cal.usable)
        self.assertGreaterEqual(cal.frac_cut, MIN_FRAC_CUT)
        self.assertIn("下限", cal.note)

    def test_quiet_empty_not_false_positive(self):
        empty = self._empty()
        cal = calibrate_subcarrier(empty, room="t")
        for w in empty:
            self.assertFalse(cal.is_present(w))

    def test_person_detected(self):
        empty = self._empty()
        cal = calibrate_subcarrier(empty, room="t")
        self.assertTrue(cal.is_present(self._person(empty[0], frac=0.8)))

    def test_noisy_empty_marks_unusable(self):
        """空场自己就把大部分子载波打偏 → 判据在这个位置没有分辨力。"""
        noisy = [
            [float(5 + i) * (1.5 if k % 2 else 0.5) for i in range(self.N_SUB)]
            for k in range(40)
        ]
        cal = calibrate_subcarrier(noisy, room="p2")
        self.assertFalse(cal.usable)
        self.assertEqual(cal.frac_cut, 1.0)
        self.assertIn("停用", cal.note)

    def test_roundtrip(self):
        cal = calibrate_subcarrier(self._empty(), room="主卧")
        again = SubcarrierBaseline.from_dict(cal.to_dict())
        self.assertEqual(again.active, cal.active)
        self.assertEqual(again.usable, cal.usable)
        self.assertAlmostEqual(again.frac_cut, cal.frac_cut, places=6)

    def test_combined_falls_back_when_unusable(self):
        """判据停用时，组合结果必须与纯幅度比闸门完全一致。"""
        noisy = [
            [float(5 + i) * (1.5 if k % 2 else 0.5) for i in range(self.N_SUB)]
            for k in range(40)
        ]
        sub = calibrate_subcarrier(noisy, room="p2")
        self.assertFalse(sub.usable)
        wild = [1e3] * self.N_SUB  # 全部子载波都偏离；判据可用时会被判有人
        self.assertEqual(classify_with_subcarrier(1.00, None, wild, sub), "absent")

    def test_combined_unknown_on_stream_down(self):
        cal = calibrate_subcarrier(self._empty(), room="t")
        self.assertEqual(
            classify_with_subcarrier(None, None, [0] * self.N_SUB, cal, stream_ok=False),
            "unknown",
        )

    def test_too_few_windows_raises(self):
        with self.assertRaises(ValueError):
            calibrate_subcarrier(self._empty(n=5), room="t")


if __name__ == "__main__":
    unittest.main()
