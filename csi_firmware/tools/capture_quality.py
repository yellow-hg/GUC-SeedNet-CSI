# -*- coding: utf-8 -*-
"""Transport and signal quality checks for an ESP32 CSI capture.

This module does not classify activities. A still person, an empty room and a
moving person are all valid recordings when the transport and signal are sound.
The score is a documented quality heuristic, not an accuracy or loss estimate.
Device frames have no sequence number, so no packet-loss rate is inferred.

Defaults at 200 Hz: <100 Hz fails, 100--150 Hz warns; gaps of 100 ms warn
and 500 ms fail. Declared frame sizes are never truncated or zero-padded.
"""
from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

EXPECTED_IQ_BYTES = 128
N_SUBCARRIERS = EXPECTED_IQ_BYTES // 2
RSSI_MIN = -127
RSSI_MAX = 0


def parse_csi_strict(line: str) -> tuple[int, np.ndarray] | None:
    """Parse ``CSI,<rssi>,<byte_count>,<hex>`` without repairing bad frames.

    Other serial log lines return None. A CSI record with invalid metadata,
    invalid hex, a size mismatch or an odd number of bytes raises ValueError.
    Valid even lengths other than 128 are returned intact: the capture backend
    must count them as wrong-length frames and exclude them from segment rows.
    """
    if not isinstance(line, str):
        raise ValueError("串口行必须是文本")
    value = line.strip()
    if not value.startswith("CSI,"):
        if value == "CSI":
            raise ValueError("CSI 行缺少 RSSI、字节数和十六进制数据")
        return None
    fields = value.split(",")
    if len(fields) != 4:
        raise ValueError("CSI 行必须恰好包含 4 个字段")
    rssi_text, length_text, payload = (field.strip() for field in fields[1:])
    if not re.fullmatch(r"[+-]?\d+", rssi_text):
        raise ValueError("CSI RSSI 必须为整数")
    rssi = int(rssi_text)
    if not RSSI_MIN <= rssi <= RSSI_MAX:
        raise ValueError(f"CSI RSSI 超出合理范围 [{RSSI_MIN}, {RSSI_MAX}] dBm")
    if not re.fullmatch(r"\d+", length_text):
        raise ValueError("CSI 声明字节数必须为正整数")
    declared = int(length_text)
    if declared <= 0 or declared % 2:
        raise ValueError("CSI 声明字节数必须为正偶数（完整 I/Q 对）")
    if not payload or not re.fullmatch(r"[0-9a-fA-F]+", payload):
        raise ValueError("CSI 数据含非法十六进制字符")
    if len(payload) % 2:
        raise ValueError("CSI 十六进制数据含不完整字节")
    actual = len(payload) // 2
    if actual != declared:
        raise ValueError(f"CSI 声明 {declared} 字节，实际 {actual} 字节")
    return rssi, np.frombuffer(bytes.fromhex(payload), dtype=np.int8).copy()


def _number(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if math.isfinite(result) else None


def _count(value: Any) -> int:
    number = _number(value)
    return max(0, int(number)) if number is not None else 0


def _round(value: float | None, digits: int = 6) -> float | None:
    return round(float(value), digits) if value is not None else None


def _baseline_mean(baseline: dict) -> float | None:
    # Accept either the saved baseline itself or a preceding quality report.
    sources = [baseline]
    if isinstance(baseline.get("metrics"), dict):
        sources.append(baseline["metrics"])
    for source in sources:
        for key in ("amplitude_mean", "amp_mean", "mean_amp", "mean"):
            value = _number(source.get(key))
            if value is not None and value > 0:
                return value
    return None


def analyze_segment(
    rows: list[dict], *, duration: float, requested_seconds: float,
    stats: dict | None = None, baseline: dict | None = None,
    label: str = "", expected_hz: float = 200,
) -> dict:
    """Inspect accepted 128-byte frames and capture-level transport counters.

    ``rows`` are arrival ordered dictionaries containing an absolute monotonic
    ``t``, integer ``rssi`` and signed int8 ``iq`` (128 items). ``duration`` is
    total elapsed collection time, including periods with no valid frames.
    ``stats.started_at_monotonic`` enables separate leading/trailing gap checks.
    Without that clock anchor their total is reported, not arbitrarily assigned.

    Non-zero activity and proximity to an amplitude baseline are deliberately
    not acceptance requirements. Identical consecutive IQ frames only warn.
    """
    expected = _number(expected_hz)
    if expected is None or expected <= 0:
        raise ValueError("expected_hz 必须为有限正数")
    elapsed = _number(duration)
    requested = _number(requested_seconds)
    counters = stats or {}
    reasons: list[dict] = []
    penalties: list[int] = []

    def reason(level: str, code: str, message: str, penalty: int) -> None:
        reasons.append(dict(level=level, code=code, message=message))
        penalties.append(penalty)

    valid_rows = []
    invalid_rows = 0
    wrong_rows = 0
    for row in rows:
        try:
            t = _number(row.get("t"))
            rssi = _number(row.get("rssi"))
            iq = np.asarray(row["iq"])
            if iq.ndim != 1 or iq.size != EXPECTED_IQ_BYTES:
                wrong_rows += 1
                continue
            if (t is None or rssi is None or not rssi.is_integer()
                    or not RSSI_MIN <= rssi <= RSSI_MAX):
                invalid_rows += 1
                continue
            numeric = iq.astype(np.float64)
            if (not np.isfinite(numeric).all()
                    or np.any(numeric < -128) or np.any(numeric > 127)
                    or np.any(numeric != np.floor(numeric))):
                invalid_rows += 1
                continue
            valid_rows.append((t, rssi, numeric.astype(np.int8)))
        except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
            invalid_rows += 1

    frames = len(valid_rows)
    malformed = _count(counters.get("malformed_lines")) + invalid_rows
    wrong_length = _count(counters.get("wrong_length_lines")) + wrong_rows
    csi_lines = max(_count(counters.get("csi_lines")), frames + malformed + wrong_length)
    malformed_ratio = malformed / csi_lines if csi_lines else 0.0
    wrong_ratio = wrong_length / csi_lines if csi_lines else 0.0
    error_ratio = (malformed + wrong_length) / csi_lines if csi_lines else 0.0

    metrics = dict(
        frames=frames, received_rows=len(rows), csi_lines=csi_lines,
        malformed_lines=malformed, wrong_length_lines=wrong_length,
        malformed_ratio=_round(malformed_ratio), wrong_length_ratio=_round(wrong_ratio),
        invalid_frame_ratio=_round(error_ratio), duration_seconds=_round(elapsed),
        requested_seconds=_round(requested), expected_hz=expected,
        sampling_hz=_round(frames / elapsed) if elapsed is not None and elapsed > 0 else 0.0,
        completion_ratio=_round(elapsed / requested)
        if elapsed is not None and requested is not None and requested > 0 else None,
        rssi_mean=None, rssi_std=None, rssi_min=None, rssi_max=None,
        max_gap_ms=None, max_internal_gap_ms=None,
        leading_gap_ms=None, trailing_gap_ms=None, boundary_gap_total_ms=None,
        boundary_timing_available=False, timestamp_nonmonotonic_count=0,
        active_subcarriers=0, nominal_subcarriers=N_SUBCARRIERS,
        amplitude_mean=None, active_amplitude_mean=None, temporal_std=None,
        clipping_ratio=None, duplicate_iq_ratio=None, amplitude_ratio=None,
        label=str(label),
    )
    if elapsed is None or elapsed <= 0 or requested is None or requested <= 0:
        reason("fail", "invalid_duration", "采集时长或请求时长无效，无法核算采样率。", 60)
    elif elapsed < requested * 0.9:
        reason("fail", "incomplete_duration", "实际采集时长不足请求时长的 90%。", 45)
    elif elapsed < requested * 0.98:
        reason("warn", "short_duration", "实际采集时长不足请求时长的 98%。", 10)
    if counters.get("cancelled"):
        reason("fail", "cancelled", "采集被取消，该段需要重采。", 60)
    if counters.get("transport_error"):
        reason("fail", "transport_error", f"串口传输中断：{counters['transport_error']}", 60)
    if malformed:
        level = "fail" if malformed_ratio >= 0.05 else "warn"
        reason(level, "malformed_frames", f"发现 {malformed} 条格式错误的 CSI 帧。", 40 if level == "fail" else 5)
    if wrong_length:
        level = "fail" if wrong_ratio >= 0.05 else "warn"
        reason(level, "wrong_frame_length", f"发现 {wrong_length} 条非 128 字节 CSI 帧，未补零或截断。", 40 if level == "fail" else 5)
    if error_ratio >= 0.05 and malformed_ratio < 0.05 and wrong_ratio < 0.05:
        reason("fail", "invalid_frame_ratio", "格式错误与错长帧合计达到 CSI 帧数的 5%。", 40)
    if frames < 2:
        reason("fail", "insufficient_frames", "有效帧不足 2 帧，无法评估完整信号。", 60)
    if frames and elapsed is not None and elapsed > 0:
        hz = frames / elapsed
        if hz < expected * 0.5:
            reason("fail", "low_sampling_rate", f"有效采样率 {hz:.1f} Hz，低于 {expected * 0.5:g} Hz。", 45)
        elif hz < expected * 0.75:
            reason("warn", "low_sampling_rate", f"有效采样率 {hz:.1f} Hz，低于建议的 {expected * 0.75:g} Hz。", 15)
        elif hz > expected * 1.5:
            reason("warn", "high_sampling_rate", f"有效采样率 {hz:.1f} Hz 明显高于设定速率，请核查时间基准。", 5)

    if frames:
        ts = np.array([row[0] for row in valid_rows], dtype=np.float64)
        rssi = np.array([row[1] for row in valid_rows], dtype=np.float64)
        iq = np.stack([row[2] for row in valid_rows])
        amp = np.linalg.norm(iq.astype(np.float64).reshape(frames, N_SUBCARRIERS, 2), axis=2)
        active_mask = np.mean(amp > 0, axis=0) >= 0.1
        active = int(active_mask.sum())
        clips = float(np.mean((iq == -128) | (iq == 127)))
        duplicates = float(np.mean(np.all(iq[1:] == iq[:-1], axis=1))) if frames > 1 else 0.0
        diff = np.diff(ts)
        nonmonotonic = int(np.sum(diff <= 0))
        internal_gap = float(max(0.0, np.max(diff))) if diff.size else 0.0
        gap_candidates = [internal_gap]
        metrics.update(
            rssi_mean=_round(rssi.mean()), rssi_std=_round(rssi.std()),
            rssi_min=int(rssi.min()), rssi_max=int(rssi.max()),
            active_subcarriers=active, amplitude_mean=_round(amp.mean()),
            active_amplitude_mean=_round(amp[:, active_mask].mean()) if active else 0.0,
            temporal_std=_round(amp.std(axis=0).mean()),
            clipping_ratio=_round(clips), duplicate_iq_ratio=_round(duplicates),
            timestamp_nonmonotonic_count=nonmonotonic,
            max_internal_gap_ms=_round(internal_gap * 1000, 3),
            observed_span_seconds=_round(max(0.0, ts[-1] - ts[0])),
        )
        if nonmonotonic:
            reason("fail", "nonmonotonic_timestamps", "有效帧时间戳重复或倒退，无法信任时间轴。", 50)
        started = _number(counters.get("started_at_monotonic"))
        if elapsed is not None and elapsed > 0:
            if started is not None:
                ended = started + elapsed
                leading = max(0.0, ts[0] - started)
                trailing = max(0.0, ended - ts[-1])
                gap_candidates.extend([leading, trailing])
                metrics.update(
                    boundary_timing_available=True,
                    leading_gap_ms=_round(leading * 1000, 3),
                    trailing_gap_ms=_round(trailing * 1000, 3),
                    boundary_gap_total_ms=_round((leading + trailing) * 1000, 3),
                )
                if ts.min() < started - 0.05 or ts.max() > ended + 0.05:
                    reason("fail", "timestamps_outside_capture", "帧时间戳超出本次采集的单调时钟范围。", 50)
            else:
                # The unobserved time is measurable; its allocation is unknown.
                boundary = max(0.0, elapsed - max(0.0, ts[-1] - ts[0]))
                metrics["boundary_gap_total_ms"] = _round(boundary * 1000, 3)
                gap_candidates.append(boundary)
                if ts[-1] - ts[0] > elapsed + 0.05:
                    reason("fail", "timestamps_outside_capture", "帧时间跨度超过本次采集时长。", 50)
        max_gap = max(gap_candidates)
        metrics["max_gap_ms"] = _round(max_gap * 1000, 3)
        # Tolerances avoid floating-point boundary noise at exactly 100/500 ms.
        if max_gap >= 0.5 - 1e-9:
            reason("fail", "capture_gap", f"首尾或中间有 {max_gap * 1000:.0f} ms 无有效帧，达到 500 ms。", 45)
        elif max_gap >= 0.1 - 1e-9:
            reason("warn", "capture_gap", f"首尾或中间有 {max_gap * 1000:.0f} ms 无有效帧，达到 100 ms。", 10)
        if not np.any(amp):
            reason("fail", "all_zero_signal", "全部 I/Q 为零，没有可用 CSI 信号。", 70)
        elif active < 32:
            reason("fail", "too_few_subcarriers", f"仅 {active} 个子载波持续有信号，少于 32 个。", 45)
        elif active < 48:
            reason("warn", "few_subcarriers", f"仅 {active} 个子载波持续有信号，少于建议的 48 个。", 15)
        if clips >= 0.10:
            reason("fail", "iq_clipping", f"{clips:.1%} I/Q 数值达到 int8 端点，存在严重削顶。", 45)
        elif clips >= 0.01:
            reason("warn", "iq_clipping", f"{clips:.1%} I/Q 数值达到 int8 端点，需检查增益。", 10)
        if duplicates >= 0.95 and frames >= 10 and np.any(amp):
            reason("warn", "repeated_iq", "超过 95% 相邻帧 I/Q 完全相同；静态场景可能如此，请核查采集流。", 5)
        if rssi.mean() < -85:
            reason("warn", "weak_rssi", f"平均 RSSI {rssi.mean():.1f} dBm，链路偏弱。", 10)
        if rssi.std() > 12:
            reason("warn", "unstable_rssi", f"RSSI 标准差 {rssi.std():.1f} dB，链路波动较大。", 5)

    result = dict(status="pass", score=100, reasons=reasons, metrics=metrics)
    if baseline is not None:
        reference = _baseline_mean(baseline) if isinstance(baseline, dict) else None
        comparison = dict(available=False, amplitude_mean=reference,
                          amplitude_ratio=None, amplitude_delta=None,
                          change_percent=None, direction=None)
        current = metrics["amplitude_mean"]
        if reference is not None and current is not None:
            ratio = current / reference
            comparison.update(
                available=True, amplitude_ratio=_round(ratio),
                amplitude_delta=_round(current - reference),
                change_percent=_round((ratio - 1) * 100, 3),
                direction="increase" if ratio > 1.01 else "decrease" if ratio < 0.99 else "stable",
            )
            metrics["amplitude_ratio"] = _round(ratio)
        else:
            reason("warn", "baseline_unavailable", "幅度基准无效或当前无有效帧，暂不能比较增强或衰减。", 5)
        result["baseline"] = comparison
    score = max(0, 100 - sum(penalties))
    if any(item["level"] == "fail" for item in reasons):
        result.update(status="fail", score=min(49, score))
    elif reasons:
        result.update(status="warn", score=min(94, max(50, score)))
    return result
