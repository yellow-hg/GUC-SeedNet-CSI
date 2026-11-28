# -*- coding: utf-8 -*-
"""Capture-quality boundaries; synthetic I/Q contains 52 real active carriers."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "csi_firmware" / "tools"))
from capture_quality import analyze_segment, parse_csi_strict


NULL_CARRIERS = [0, 1, 2, 3, 4, 5, 32, 59, 60, 61, 62, 63]


def signal_rows(hz=200, seconds=2.0, start=100.0, *, static=False):
    rng = np.random.default_rng(42)
    rows = []
    for i in range(round(hz * seconds)):
        iq = np.full((64, 2), 18, dtype=np.int8)
        if not static:
            iq += rng.integers(-2, 3, iq.shape, dtype=np.int8)
        iq[NULL_CARRIERS] = 0
        rows.append(dict(t=start + i / hz, rssi=-55, iq=iq.reshape(-1)))
    return rows


def quality(rows=None, **kwargs):
    return analyze_segment(
        signal_rows() if rows is None else rows,
        duration=kwargs.pop("duration", 2), requested_seconds=kwargs.pop("requested_seconds", 2),
        stats=kwargs.pop("stats", {"started_at_monotonic": 100.0}), **kwargs,
    )


def codes(report):
    return {item["code"] for item in report["reasons"]}


def test_strict_parser_keeps_signed_bytes_and_ignores_logs():
    iq = np.array([-128, 127, -1, 0], dtype=np.int8)
    rssi, parsed = parse_csi_strict(" CSI,-60,4," + iq.tobytes().hex() + "\r\n")
    assert rssi == -60
    assert parsed.dtype == np.int8
    np.testing.assert_array_equal(parsed, iq)
    assert parse_csi_strict("I (12) tx: connected") is None
    assert parse_csi_strict("CSI_STATS,200,0") is None
    assert parse_csi_strict("") is None


@pytest.mark.parametrize("line", [
    "CSI", "CSI,-55,4", "CSI,-55,4,0000", "CSI,-55,2,00000000",
    "CSI,-55,3,000000", "CSI,-55,0,", "CSI,-55,2,000",
    "CSI,-55,2,gggg", "CSI,-55,2,00 00", "CSI,-55,2,0000,extra",
    "CSI,5,2,0000", "CSI,-128,2,0000", "CSI,-55.5,2,0000",
    "CSI,-55,nope,0000", "CSI,-55,-2,0000",
])
def test_strict_parser_rejects_corrupt_metadata_and_payload(line):
    with pytest.raises(ValueError):
        parse_csi_strict(line)


def test_valid_short_frame_is_returned_intact_for_backend_to_count():
    rssi, iq = parse_csi_strict("CSI,-55,4,01020304")
    assert rssi == -55
    assert iq.tolist() == [1, 2, 3, 4]


def test_good_52_carrier_capture_passes_and_does_not_invent_loss():
    report = quality()
    assert report["status"] == "pass"
    assert report["score"] == 100
    assert report["metrics"]["active_subcarriers"] == 52
    assert report["metrics"]["sampling_hz"] == 200
    assert report["metrics"]["frames"] == 400
    assert report["metrics"]["max_gap_ms"] == 5
    assert not any("loss" in key or "丢包" in key for key in report["metrics"])
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("label", ["empty", "sit", "lie", "静坐"])
def test_static_signal_remains_usable_for_every_label(label):
    report = quality(signal_rows(static=True), label=label)
    assert report["status"] == "warn"  # repetition is advisory, never failure
    assert report["metrics"]["temporal_std"] == 0
    assert codes(report) == {"repeated_iq"}
    assert not any(reason["level"] == "fail" for reason in report["reasons"])


@pytest.mark.parametrize("hz,status", [(200, "pass"), (150, "pass"), (100, "warn"), (99, "fail")])
def test_sampling_rate_boundaries(hz, status):
    report = quality(signal_rows(hz=hz))
    assert report["status"] == status
    assert report["metrics"]["sampling_hz"] == hz


@pytest.mark.parametrize("gap_start,gap_end,metric", [
    (100.0, 100.6, "leading_gap_ms"),
    (100.7, 101.3, "max_internal_gap_ms"),
    (101.4, 102.0, "trailing_gap_ms"),
])
def test_detects_leading_middle_and_trailing_outages(gap_start, gap_end, metric):
    rows = [row for row in signal_rows() if not gap_start <= row["t"] < gap_end]
    report = quality(rows)
    assert report["status"] == "fail"
    assert "capture_gap" in codes(report)
    assert report["metrics"][metric] >= 500


def test_gap_detected_even_if_average_rate_is_above_150hz():
    rows = signal_rows(hz=250)
    rows = [row for row in rows if not 100.7 <= row["t"] < 101.25]
    report = quality(rows)
    assert report["metrics"]["sampling_hz"] > 150
    assert report["status"] == "fail"
    assert "capture_gap" in codes(report)


def test_boundary_gap_is_not_assigned_to_unknown_side():
    report = quality(signal_rows(seconds=1.4), stats={})
    assert report["status"] == "fail"
    assert report["metrics"]["leading_gap_ms"] is None
    assert report["metrics"]["trailing_gap_ms"] is None
    assert report["metrics"]["boundary_gap_total_ms"] >= 600


def test_all_zero_signal_fails():
    rows = signal_rows()
    for row in rows:
        row["iq"] = np.zeros(128, np.int8)
    report = quality(rows)
    assert report["status"] == "fail"
    assert "all_zero_signal" in codes(report)
    assert report["metrics"]["active_subcarriers"] == 0


def test_malformed_and_wrong_length_counters_use_csi_denominator():
    report = quality(stats=dict(csi_lines=500, malformed_lines=50, wrong_length_lines=50,
                               started_at_monotonic=100.0))
    assert report["status"] == "fail"
    assert report["metrics"]["malformed_ratio"] == 0.1
    assert report["metrics"]["wrong_length_ratio"] == 0.1
    assert {"malformed_frames", "wrong_frame_length"} <= codes(report)


def test_combined_error_threshold_and_small_error_warning():
    report = quality(stats=dict(csi_lines=424, malformed_lines=12, wrong_length_lines=12,
                               started_at_monotonic=100.0))
    assert report["status"] == "fail"
    assert "invalid_frame_ratio" in codes(report)
    report = quality(stats=dict(csi_lines=401, malformed_lines=1, started_at_monotonic=100.0))
    assert report["status"] == "warn"


def test_invalid_rows_are_rejected_without_silent_byte_wrapping_or_padding():
    rows = signal_rows()
    rows[0]["iq"] = [0] * 127
    rows[1]["iq"] = [256] * 128
    report = quality(rows)
    assert report["metrics"]["frames"] == 398
    assert report["metrics"]["wrong_length_lines"] == 1
    assert report["metrics"]["malformed_lines"] == 1
    assert {"wrong_frame_length", "malformed_frames"} <= codes(report)


def test_serious_iq_clipping_fails():
    rows = signal_rows()
    for row in rows:
        row["iq"][12:48] = 127
    report = quality(rows)
    assert report["status"] == "fail"
    assert "iq_clipping" in codes(report)


def test_dead_guard_carriers_are_allowed_but_near_empty_channel_fails():
    rows = signal_rows()
    for row in rows:
        row["iq"][32:] = 0
    report = quality(rows)
    assert report["status"] == "fail"
    assert "too_few_subcarriers" in codes(report)


@pytest.mark.parametrize("direction,ratio", [("increase", 2), ("decrease", 0.5)])
def test_amplitude_increase_and_decrease_are_both_valid(direction, ratio):
    report = quality()
    mean = report["metrics"]["amplitude_mean"]
    baseline = {"amplitude_mean": mean / ratio}
    result = quality(baseline=baseline)
    assert result["status"] == "pass"
    assert result["baseline"]["direction"] == direction
    assert result["baseline"]["amplitude_ratio"] == pytest.approx(ratio)


def test_zero_baseline_does_not_divide_by_zero():
    report = quality(baseline={"amplitude_mean": 0})
    assert report["baseline"]["available"] is False
    assert "baseline_unavailable" in codes(report)
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("stats,code", [
    ({"cancelled": True}, "cancelled"),
    ({"transport_error": "device disconnected"}, "transport_error"),
])
def test_cancel_and_transport_failure_cannot_pass(stats, code):
    report = quality(stats=dict(started_at_monotonic=100.0, **stats))
    assert report["status"] == "fail"
    assert code in codes(report)


def test_no_frames_and_invalid_timing_have_finite_json_metrics():
    report = quality([], duration=float("nan"))
    assert report["status"] == "fail"
    assert {"invalid_duration", "insufficient_frames"} <= codes(report)
    json.dumps(report, allow_nan=False)


def test_short_recording_and_timestamp_regression_fail():
    report = quality(signal_rows(seconds=1), duration=1)
    assert report["status"] == "fail"
    assert "incomplete_duration" in codes(report)
    rows = signal_rows()
    rows[20]["t"] = rows[19]["t"]
    report = quality(rows)
    assert report["status"] == "fail"
    assert "nonmonotonic_timestamps" in codes(report)


def test_invalid_expected_rate_is_a_configuration_error():
    with pytest.raises(ValueError):
        quality(expected_hz=0)
