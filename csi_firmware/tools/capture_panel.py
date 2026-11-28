# -*- coding: utf-8 -*-
"""Local CSI collection service; no model, Torch, or network service required.

Timestamps are host monotonic reception times, not device timestamps. Firmware
has no packet sequence field: CSV frame_id is a local counter, not packet loss
evidence. Importing this module never opens a port or starts a worker.
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import json
import math
import os
from pathlib import Path
import re
import sys
import threading
import time
import uuid
from contextlib import asynccontextmanager
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field, field_validator

from capture_quality import analyze_segment, parse_csi_strict

VERSION = "1.0.0"
# Python 3.12/Windows monotonic() uses coarse GetTickCount64 (15.6 ms).
# perf_counter() is also monotonic, with QPC precision suitable for 200 Hz CSI.
capture_clock = time.perf_counter
HERE = Path(__file__).resolve().parent
LABELS = [
    {"id": key, "name": name, "tip": tip}
    for key, name, tip in [
        ("empty", "空场", "所有人离开感知区域，保持空场"),
        ("walk", "行走", "在标记区域持续自然行走"),
        ("run", "跑步", "按采集协议持续跑步"),
        ("turn", "转身", "按节奏重复转身"),
        ("jump", "跳跃", "在安全条件下重复跳跃"),
        ("wave", "挥手", "站立重复挥手"),
        ("squat", "蹲下", "重复蹲下起立"),
        ("fall", "模拟跌倒", "由健康志愿者在保护垫与陪护下模拟，勿让老人试做"),
        ("sit", "静坐", "坐着保持不动"),
        ("lie", "静卧", "已躺下后保持静止；不要混入躺下动作"),
        ("stand", "静站", "站立保持静止"),
        ("standup", "坐下起立", "重复坐下与起立"),
        ("fastsit", "快速坐下", "在稳固座椅上快速坐下，与跌倒区分"),
        ("liedown", "躺下动作", "从起始姿势执行躺下过程，与静卧分开"),
    ]
]
ACTIVE_PHASES = {"preparing", "recording", "gap"}


def safe_component(value: str) -> str:
    value = value.strip()
    if (not value or len(value) > 48 or ".." in value
            or re.search(r'[<>:"/\\|?*\x00-\x1f]', value)
            or value.endswith((".", " "))
            or value.split(".")[0].upper() in
            {"CON", "PRN", "AUX", "NUL", *[f"COM{i}" for i in range(1, 10)],
             *[f"LPT{i}" for i in range(1, 10)]}):
        raise ValueError("人员、房间、位置和批次名称须为1–48字，不能含路径符号、..或系统保留名")
    return value


def plain(value):
    """Take an independent JSON-safe snapshot, including quality-engine NumPy values."""
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, collections.deque)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path: Path, payload):
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(plain(payload), ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


class ConnectIn(BaseModel):
    port: str = "COM12"
    demo: bool = False
    baud: int = Field(921600, ge=9600, le=3000000)


class StartIn(BaseModel):
    subject: str
    room: str
    position: str
    session: str = "session"
    height_cm: float | None = Field(None, ge=0, le=500)
    distance_m: float | None = Field(None, ge=0, le=100)
    label: str
    segments: int = Field(10, ge=1, le=300)
    seconds: float = Field(10, ge=0.1, le=120)
    prepare_seconds: float = Field(5, ge=0, le=120)
    gap_seconds: float = Field(3, ge=0, le=120)
    operator: str = Field("", max_length=120)
    notes: str = Field("", max_length=2000)
    expected_hz: float = Field(200, ge=1, le=2000)

    @field_validator("subject", "room", "position", "session")
    @classmethod
    def check_component(cls, value):
        return safe_component(value)

    @field_validator("label")
    @classmethod
    def check_label(cls, value):
        if value not in {x["id"] for x in LABELS}:
            raise ValueError("未知动作标签")
        return value


class BaselineIn(BaseModel):
    seconds: float = Field(5, ge=0.1, le=30)
    prepare_seconds: float = Field(10, ge=0, le=120)
    room: str | None = None
    position: str | None = None
    height_cm: float | None = Field(None, ge=0, le=500)
    distance_m: float | None = Field(None, ge=0, le=100)


class ReviewIn(BaseModel):
    segment_id: str
    review: Literal["confirmed", "excluded"]
    note: str = Field("", max_length=2000)


class CaptureController:
    def __init__(self, data_dir: str | Path | None = None):
        _resolved = Path(data_dir or HERE / "raw" / "capture").resolve()
        # 安全护栏：Windows 临时目录会被磁盘清理/重启策略回收，采集数据放这里等于随时丢失。
        _tmp_roots = []
        for _k in ("TEMP", "TMP"):
            _v = os.environ.get(_k)
            if _v:
                _tmp_roots.append(Path(_v).resolve())
        _tmp_roots.append(Path("C:/Windows/Temp").resolve())
        # pytest 的 tmp_path（...\pytest-12\...）是测试隔离目录，显式放行；
        # 其余系统临时目录仍然拒绝（生产采集数据不得落 Temporary）。
        _is_pytest_tmp = any(str(part).startswith("pytest-")
                             for part in _resolved.parts)
        if not _is_pytest_tmp:
            for _t in _tmp_roots:
                try:
                    _resolved.relative_to(_t)
                except ValueError:
                    continue
                raise SystemExit(
                    "[拒绝启动] 输出目录位于系统临时目录: " + str(_resolved)
                    + "\n           请改用: --output-root " + str(HERE / "raw" / "capture"))
        self.data_dir = _resolved
        self.lock = threading.RLock()
        self.operation_lock = threading.RLock()
        self.connection = dict(connected=False, source=None, port=None, error=None)
        self.live = dict(sampling_hz=0.0, rssi=None, amplitude_mean=None,
                         active_subcarriers=0, frames=0, malformed_lines=0,
                         wrong_length_lines=0)
        self.waveform = collections.deque(maxlen=240)
        self.heatmap = collections.deque(maxlen=80)
        self.subcarriers = [0.0] * 64
        self.arrivals = collections.deque(maxlen=1000)
        self.last_frame = None
        self.baseline = None
        self.capture = dict(phase="idle", remaining_seconds=0.0, current_index=0,
                            target=0, label=None, message="连接设备后选择动作并开始采集")
        self._deadline = None
        self._stream_cancel = threading.Event()
        self._batch_cancel = threading.Event()
        self._baseline_cancel = threading.Event()
        self._stream_thread = self._batch_thread = self._baseline_thread = None
        self._serial = None
        self._active = None
        self._baseline_rows = None
        self._batch_error = None
        self._batch = None
        self._segments = []
        self._stats = dict(csi_lines=0, malformed_lines=0, wrong_length_lines=0,
                           byte_lengths={})
        self._restore()

    def _restore(self):
        """Restore saved batches, and mark interrupted manifests instead of resuming silently."""
        if not self.data_dir.exists():
            return
        manifests = sorted(self.data_dir.rglob("manifest.json"), key=lambda p: p.stat().st_mtime)
        for path in manifests:
            try:
                manifest = json.loads(path.read_text(encoding="utf-8"))
                saved = []
                for item in manifest.get("segments", []):
                    sidecar = Path(item["sidecar_path"]).resolve()
                    if not sidecar.is_relative_to(self.data_dir):
                        continue
                    try:
                        item = json.loads(sidecar.read_text(encoding="utf-8"))
                    except (OSError, ValueError):
                        continue
                    item["sidecar_path"] = str(sidecar)
                    # Eligibility is derived, never trusted from an old manifest.
                    item["eligible"] = self._eligible(item)
                    self._segments.append(item)
                    saved.append(item)
                manifest["segments"] = saved
                manifest["manifest_path"] = str(path.resolve())
                if manifest.get("phase") in ACTIVE_PHASES:
                    manifest["phase"] = "interrupted"
                    manifest["message"] = "上次进程中断；已保存记录保留，请新建批次"
                if self._batch is None or manifest.get("created_at", "") >= self._batch.get("created_at", ""):
                    self._batch = manifest
            except (OSError, ValueError, KeyError):
                continue
        # A process killed during recording may leave a sidecar not yet in manifest.
        known = {s["id"] for s in self._segments}
        for path in self.data_dir.rglob("segment_*.json"):
            try:
                item = json.loads(path.read_text(encoding="utf-8"))
                if item.get("id") and item["id"] not in known:
                    item["sidecar_path"] = str(path.resolve())
                    item["eligible"] = self._eligible(item)
                    self._segments.append(item)
                    known.add(item["id"])
            except (OSError, ValueError):
                pass
        self._segments.sort(key=lambda s: s.get("created_at", ""))

    @staticmethod
    def _eligible(item):
        return bool(item.get("source") == "serial"
                    and not item.get("demo_excluded_from_training", False)
                    and item.get("quality", {}).get("status") == "pass"
                    and item.get("review") == "confirmed")

    @staticmethod
    def _baseline_matches(baseline, metadata, source):
        context = (baseline or {}).get("context", {})
        return bool(baseline and baseline.get("valid")
                    and baseline.get("phase") == "complete"
                    and baseline.get("quality", {}).get("status") == "pass"
                    and baseline.get("source") == source
                    and context.get("room") and context.get("position")
                    and all(context.get(k) == metadata.get(k)
                            for k in ("room", "position", "height_cm", "distance_m")))

    def _busy(self):
        return (self.capture["phase"] in ACTIVE_PHASES
                or (self.baseline or {}).get("phase") in {"preparing", "recording"}
                or bool(self._batch_thread and self._batch_thread.is_alive())
                or bool(self._baseline_thread and self._baseline_thread.is_alive()))

    def snapshot(self):
        with self.lock:
            now = capture_clock()
            con = dict(self.connection)
            con["last_frame_age_s"] = (round(now - self.last_frame, 3)
                                       if self.last_frame is not None else None)
            live = dict(self.live)
            # An unplugged/quiet device must not keep showing its old rate.
            recent = [t for t in self.arrivals if now - t <= 5]
            live["sampling_hz"] = (round((len(recent) - 1) / (recent[-1] - recent[0]), 1)
                                   if len(recent) > 1 and recent[-1] > recent[0]
                                   and now - recent[-1] < 1 else 0.0)
            live.update(waveform=list(self.waveform), subcarriers=self.subcarriers,
                        heatmap=list(self.heatmap))
            capture = dict(self.capture)
            current_segments = self._batch.get("segments", []) if self._batch else []
            capture["attempts_completed"] = len(current_segments)
            capture["eligible_segments"] = sum(bool(s.get("eligible")) for s in current_segments)
            capture["pass_segments"] = sum(s.get("quality", {}).get("status") == "pass"
                                           for s in current_segments)
            if self._deadline is not None and capture["phase"] in ACTIVE_PHASES:
                capture["remaining_seconds"] = round(max(0, self._deadline - now), 2)
            baseline = dict(self.baseline) if self.baseline else None
            if baseline and baseline.get("phase") in {"preparing", "recording"}:
                baseline["remaining_seconds"] = round(max(0, baseline["deadline"] - now), 2)
            return plain(dict(connection=con, live=live, capture=capture,
                              segments=self._segments[-100:], baseline=baseline,
                              output_root=str(self.data_dir), labels=LABELS,
                              version=VERSION, app="watchman-capture",
                              timestamp_semantics="host_monotonic_reception; local frame_id; no device packet-loss measurement"))

    def connect(self, request: ConnectIn):
        with self.operation_lock:
            with self.lock:
                if self._busy():
                    raise RuntimeError("采集或空场基线进行中，请先停止再切换连接")
            self.disconnect()
            ser = None
            if not request.demo:
                import serial
                if not request.port.strip():
                    raise ValueError("请选择接收板串口，默认COM12")
                try:
                    ser = serial.Serial(port=None, baudrate=request.baud, timeout=0.05)
                    # Configure before open: setting DTR after open may reset the board.
                    ser.dtr = False
                    ser.rts = False
                    ser.port = request.port
                    ser.open()
                except Exception as exc:
                    msg = (f"无法打开 {request.port}：{exc}。请检查RX板/驱动；若被占用，"
                           "请在对应串口工具、serial_live或其他采集程序中手动停止后重试，本面板不会结束其他进程。")
                    with self.lock:
                        self.connection.update(connected=False, source=None,
                                               port=request.port, error=msg)
                    raise ValueError(msg) from exc
            with self.lock:
                self.connection = dict(connected=True,
                                       source="demo" if request.demo else "serial",
                                       port="DEMO" if request.demo else request.port, error=None)
                self.live.update(frames=0, malformed_lines=0, wrong_length_lines=0)
                self.waveform.clear(); self.heatmap.clear(); self.arrivals.clear()
                self.last_frame = None
                self.baseline = None
                self._stats = dict(csi_lines=0, malformed_lines=0, wrong_length_lines=0,
                                   byte_lengths={})
                self._serial = ser
                self._stream_cancel = threading.Event()
                stop = self._stream_cancel
                target = self._demo_loop if request.demo else self._serial_loop
                self._stream_thread = threading.Thread(target=target, args=(stop,), daemon=True)
                self._stream_thread.start()
            return dict(ok=True, message="演示数据已隔离，永不进入训练集" if request.demo else "串口已打开，等待CSI帧")

    def disconnect(self):
        with self.operation_lock:
            self.stop()
            self._baseline_cancel.set()
            bt = self._baseline_thread
            if bt and bt is not threading.current_thread():
                bt.join(timeout=3)
            self._stream_cancel.set()
            ser = self._serial
            if ser:
                try:
                    ser.close()
                except Exception:
                    pass
            thread = self._stream_thread
            if thread and thread is not threading.current_thread():
                thread.join(timeout=2)
            with self.lock:
                self.connection.update(connected=False)
                self._serial = None
            return dict(ok=True, message="已断开；未完成动作段保留为无效段")

    def _transport_failed(self, exc):
        with self.lock:
            message = f"串口读取中断：{exc}。检查USB和供电，确认端口后重新连接。"
            self.connection.update(connected=False, error=message)
            self._batch_error = message
            self._batch_cancel.set()
            self._baseline_cancel.set()

    def _serial_loop(self, stop):
        buf = bytearray()
        try:
            while not stop.is_set():
                ser = self._serial
                chunk = ser.read(max(1, min(getattr(ser, "in_waiting", 0), 4096)))
                if not chunk:
                    continue
                buf.extend(chunk)
                if len(buf) > 262144:
                    buf.clear()
                    with self.lock:
                        self._stats["malformed_lines"] += 1
                        self.live["malformed_lines"] += 1
                    continue
                while b"\n" in buf:
                    pos = buf.index(b"\n")
                    line = bytes(buf[:pos]); del buf[:pos + 1]
                    self.feed_line(line.decode("ascii", errors="replace").strip())
        except Exception as exc:
            if not stop.is_set():
                self._transport_failed(exc)
        finally:
            try:
                if self._serial:
                    self._serial.close()
            except Exception:
                pass

    def _demo_loop(self, stop):
        rng = np.random.default_rng(7)
        n = 0
        deadline = capture_clock()
        while not stop.is_set():
            iq = np.clip(np.rint(rng.normal(0, 5, 128) + math.sin(n / 30)), -127, 127).astype(np.int8)
            iq.reshape(64, 2)[[0, 1, 2, 3, 4, 5, 32, 59, 60, 61, 62, 63]] = 0
            self.feed_line("CSI,-56,128," + iq.tobytes().hex())
            n += 1
            # Event.wait(5 ms) rounds to ~15.6 ms on Windows. Python's sleep
            # uses a high-resolution waitable timer; timestamps remain actual
            # host receptions, and missed deadlines never generate fake frames.
            deadline += 0.005
            delay = deadline - capture_clock()
            if delay > 0:
                time.sleep(delay)
            else:
                deadline = capture_clock()

    def feed_line(self, line: str, received_at: float | None = None):
        """Single parser for the serial and explicitly marked demo transports."""
        line = line.strip()
        if not line.startswith("CSI,") and line != "CSI":
            return
        with self.lock:
            self._stats["csi_lines"] += 1
            try:
                declared = int(line.split(",", 3)[2])
                key = str(declared)
                lengths = self._stats["byte_lengths"]
                lengths[key] = lengths.get(key, 0) + 1
            except (ValueError, IndexError):
                pass
            try:
                parsed = parse_csi_strict(line)
            except ValueError:
                self._stats["malformed_lines"] += 1
                self.live["malformed_lines"] += 1
                return
            if parsed is None:
                return
            rssi, iq = parsed
            iq = np.asarray(iq, dtype=np.int8).reshape(-1)
            if len(iq) != 128:
                self._stats["wrong_length_lines"] += 1
                self.live["wrong_length_lines"] += 1
                return
            now = capture_clock() if received_at is None else float(received_at)
            pairs = iq.astype(np.float32).reshape(64, 2)
            amp = np.sqrt(np.sum(pairs * pairs, axis=1))
            values = amp.tolist()
            mean = float(amp.mean())
            self.last_frame = now
            self.arrivals.append(now)
            self.live.update(rssi=int(rssi), amplitude_mean=mean,
                             active_subcarriers=int(np.count_nonzero(amp)),
                             frames=self.live["frames"] + 1)
            self.subcarriers = values
            # Heatmaps are decimated for display only; recording keeps every valid frame.
            if self.live["frames"] % 5 == 0:
                self.waveform.append(dict(t=round(now, 6), amp=mean, rssi=int(rssi)))
                self.heatmap.append(values)
            row = dict(t=now, rssi=int(rssi), iq=iq.tolist())
            if self.capture["phase"] == "recording" and self._active is not None:
                self._active["rows"].append(row)
            if self._baseline_rows is not None:
                self._baseline_rows.append(row)

    def _stats_copy(self):
        return plain(self._stats)

    def _stats_delta(self, start, started, cancelled=False, transport_error=None):
        out = {key: self._stats[key] - start[key]
               for key in ("csi_lines", "malformed_lines", "wrong_length_lines")}
        out.update(cancelled=bool(cancelled), transport_error=transport_error,
                   started_at_monotonic=started,
                   byte_lengths={key: value - start["byte_lengths"].get(key, 0)
                                 for key, value in self._stats["byte_lengths"].items()
                                 if value - start["byte_lengths"].get(key, 0)})
        return out

    def _manifest_save(self):
        if self._batch:
            write_json(Path(self._batch["manifest_path"]), self._batch)

    def start(self, request: StartIn):
        with self.operation_lock, self.lock:
            if not self.connection["connected"]:
                raise RuntimeError("请先连接RX串口或明确选择演示模式")
            if self._busy():
                raise RuntimeError("已有采集或空场基线任务，请先停止或等待完成")
            meta = request.model_dump()
            source = self.connection["source"]
            if self.baseline and not self._baseline_matches(self.baseline, meta, source):
                self.baseline.update(valid=False,
                                     message="基线与本批次房间/位置/高度/距离不一致或质量未通过，请重新采空场；本批不使用该基线")
            now = dt.datetime.now().astimezone()
            uid = now.strftime("%H%M%S_%f") + "_" + uuid.uuid4().hex[:8]
            directory = (self.data_dir / now.strftime("%Y%m%d") / request.subject
                         / request.room / request.position
                         / (("DEMO_" if source == "demo" else "") + request.session + "_" + uid))
            if not directory.resolve().is_relative_to(self.data_dir):
                raise ValueError("输出路径越出采集目录，请检查目录链接")
            directory.mkdir(parents=True, exist_ok=False)
            self._batch = dict(version=VERSION, id=uid, created_at=now.isoformat(), source=source,
                               meta=meta, output_dir=str(directory),
                               manifest_path=str(directory / "manifest.json"),
                               phase="preparing", segments=[],
                               timestamp_semantics="host_monotonic_reception; no firmware sequence; local frame_id",
                               demo_excluded_from_training=source == "demo")
            self._batch_cancel = threading.Event()
            self._batch_error = None
            self.capture.update(phase="preparing", current_index=1, target=request.segments,
                                label=request.label, subject=request.subject, room=request.room,
                                position=request.position, session=request.session,
                                message="准备采集；请按动作说明执行")
            self._manifest_save()
            self._batch_thread = threading.Thread(target=self._run_batch, args=(request,), daemon=True)
            self._batch_thread.start()
            return dict(ok=True, batch_id=uid, output_dir=str(directory),
                        message="新批次已创建，历史数据不会覆盖")

    def _phase_wait(self, phase, seconds, message):
        with self.lock:
            self.capture.update(phase=phase, message=message)
            self._deadline = capture_clock() + seconds
            self._batch["phase"] = phase
        return self._batch_cancel.wait(seconds)

    def _run_batch(self, request):
        try:
            for index in range(1, request.segments + 1):
                with self.lock:
                    self.capture["current_index"] = index
                    self._active = dict(rows=[], started=capture_clock(), stats=self._stats_copy())
                cancelled = self._phase_wait("preparing", request.prepare_seconds,
                                              f"第{index}/{request.segments}段：准备 {request.label}")
                if cancelled:
                    with self.lock:
                        self._active = None
                    break  # No action segment exists yet during the preparation countdown.
                with self.lock:
                    self._active.update(started=capture_clock(), stats=self._stats_copy())
                self._phase_wait("recording", request.seconds,
                                 f"第{index}/{request.segments}段：录制 {request.label}")
                self._finish_segment(request, index)
                if self._batch_cancel.is_set():
                    break
                if index < request.segments:
                    if self._phase_wait("gap", request.gap_seconds, "本段已保存，休息后继续下一段"):
                        break
            with self.lock:
                phase = ("error" if self._batch_error else
                         "stopped" if self._batch_cancel.is_set() else "complete")
                self.capture.update(phase=phase, remaining_seconds=0,
                                    message=self._batch_error or
                                    ("已停止；中断段已保存并排除训练" if phase == "stopped" else "本批次完成，请逐段人工复核"))
                self._deadline = None
                self._batch.update(phase=phase, message=self.capture["message"])
                self._manifest_save()
        except Exception as exc:
            with self.lock:
                self.capture.update(phase="error", message=f"保存或采集失败：{exc}", remaining_seconds=0)
                self._deadline = None
                if self._batch:
                    self._batch.update(phase="error", message=str(exc))
                    try:
                        self._manifest_save()
                    except OSError:
                        pass
        finally:
            with self.lock:
                self._active = None

    def _finish_segment(self, request, index):
        with self.lock:
            active = self._active
            self._active = None
            duration = max(0, capture_clock() - active["started"])
            stats = self._stats_delta(active["stats"], active["started"],
                                      self._batch_cancel.is_set(), self._batch_error)
            rows = active["rows"]
            source = self._batch["source"]
            base = plain(self.baseline) if self._baseline_matches(
                self.baseline, request.model_dump(), source) else None
            batch = self._batch
        quality = plain(analyze_segment(rows, duration=duration, requested_seconds=request.seconds,
                                        stats=stats, baseline=base, label=request.label,
                                        expected_hz=request.expected_hz))
        if stats["cancelled"] or stats["transport_error"] or not rows:
            quality["status"] = "fail"
            quality["score"] = min(49, quality.get("score", 0))
            quality.setdefault("reasons", []).append(dict(level="fail", code="capture_invalid",
                                                          message="中断、连接失败或无有效帧：禁止进入训练集"))
        directory = Path(batch["output_dir"])
        sid = batch["id"] + f"_{index:03d}"
        csv_path = directory / f"segment_{index:03d}_{request.label}.csv"
        sidecar = csv_path.with_suffix(".json")
        with csv_path.open("x", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            for frame_id, row in enumerate(rows):
                writer.writerow([frame_id, f"{row['t'] - active['started']:.9f}",
                                 row["rssi"], 64, *row["iq"]])
        item = dict(id=sid, label=request.label, source=source, subject=request.subject,
                    room=request.room, position=request.position, session=request.session,
                    meta=request.model_dump(), created_at=dt.datetime.now().astimezone().isoformat(),
                    csv_path=str(csv_path), sidecar_path=str(sidecar), quality=quality,
                    review="pending", review_note="", eligible=False, version=VERSION,
                    frame_count=len(rows), duration_seconds=duration, stats=stats,
                    timestamp_semantics="host_monotonic_reception; CSV frame_id is local, not device sequence",
                    iq_order="firmware original signed int8 byte order; imag,real interleaved",
                    baseline_path=base.get("path") if base else None,
                    baseline_context=base.get("context") if base else None,
                    demo_excluded_from_training=source == "demo")
        write_json(sidecar, item)
        with self.lock:
            self._segments.append(item)
            batch["segments"].append(item)
            if quality["status"] == "fail" and not self._batch_cancel.is_set():
                self._batch_error = "本段质量检查未通过，已停止后续录制；请检查连接和质量原因后新建剩余批次"
                self._batch_cancel.set()
            self._manifest_save()

    def stop(self):
        with self.lock:
            self._batch_cancel.set()
            thread = self._batch_thread
        if thread and thread is not threading.current_thread():
            thread.join(timeout=5)
        with self.lock:
            if thread and thread.is_alive():
                return dict(ok=True, message="正在停止并保存中断段，请稍候")
            return dict(ok=True, message="已停止；已保存历史段保留，中断段不可进入训练集")

    def start_baseline(self, seconds, prepare_seconds=10, context=None):
        with self.operation_lock, self.lock:
            if not self.connection["connected"]:
                raise RuntimeError("请先连接设备")
            if self._busy():
                raise RuntimeError("动作采集与空场基线不能同时进行，请先停止当前任务")
            self._baseline_cancel = threading.Event()
            self._baseline_rows = None
            started = capture_clock()
            source = self.connection["source"]
            self.baseline = dict(phase="preparing", remaining_seconds=prepare_seconds,
                                 deadline=started + prepare_seconds, source=source, valid=False,
                                 context=dict(context or {}),
                                 message="请操作员确认空场：所有人离开感知区域；这不是动作样本")
            self._baseline_thread = threading.Thread(target=self._run_baseline,
                                                    args=(seconds, prepare_seconds, source, dict(context or {})), daemon=True)
            self._baseline_thread.start()
            return dict(ok=True, message="正在采集独立空场基线，请确认所有人已离开")

    def _run_baseline(self, seconds, prepare_seconds, source, context):
        if self._baseline_cancel.wait(prepare_seconds):
            with self.lock:
                self.baseline.update(phase="stopped", valid=False, remaining_seconds=0,
                                     message="空场准备已取消，尚未开始采集")
            return
        with self.lock:
            started = capture_clock()
            initial = self._stats_copy()
            self._baseline_rows = []
            self.baseline.update(phase="recording", deadline=started + seconds,
                                 remaining_seconds=seconds)
        cancelled = self._baseline_cancel.wait(seconds)
        with self.lock:
            rows = self._baseline_rows or []
            self._baseline_rows = None
            duration = max(0, capture_clock() - started)
            stats = self._stats_delta(initial, started, cancelled,
                                      self.connection.get("error"))
        try:
            quality = plain(analyze_segment(rows, duration=duration, requested_seconds=seconds,
                                            stats=stats, baseline=None, label="empty", expected_hz=200))
            means = [float(np.linalg.norm(np.asarray(r["iq"], dtype=float).reshape(64, 2), axis=1).mean())
                     for r in rows]
            valid = not cancelled and quality["status"] == "pass" and bool(means)
            result = dict(phase="stopped" if cancelled else "complete" if valid else "error", source=source,
                          valid=valid, context=context, amplitude_mean=float(np.mean(means)) if means else None,
                          frames=len(rows), duration_seconds=duration, quality=quality,
                          eligible=False, message="独立空场参考，仅用于质量比较；操作员仍须确认现场无人",
                          created_at=dt.datetime.now().astimezone().isoformat(), version=VERSION)
            directory = self.data_dir / "baselines"
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / (("DEMO_" if source == "demo" else "") + "baseline_" + uuid.uuid4().hex + ".json")
            result["path"] = str(path)
            write_json(path, result)
            with self.lock:
                self.baseline = result
        except Exception as exc:
            with self.lock:
                self.baseline = dict(phase="error", source=source, amplitude_mean=None,
                                     eligible=False, message=f"基线采集失败：{exc}")

    def review(self, request: ReviewIn):
        with self.lock:
            item = next((s for s in self._segments if s["id"] == request.segment_id), None)
            if item is None:
                raise ValueError("找不到该段记录，请刷新历史列表")
            item.update(review=request.review, review_note=request.note,
                        reviewed_at=dt.datetime.now().astimezone().isoformat())
            item["eligible"] = self._eligible(item)
            write_json(Path(item["sidecar_path"]), item)
            # For an older batch, update its manifest too, without changing current batch.
            manifest_path = Path(item["sidecar_path"]).parent / "manifest.json"
            if self._batch and manifest_path == Path(self._batch["manifest_path"]):
                self._manifest_save()
            elif manifest_path.exists():
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                manifest["segments"] = [item if s["id"] == item["id"] else s
                                        for s in manifest.get("segments", [])]
                write_json(manifest_path, manifest)
            return dict(ok=True, segment=plain(item))

    def export(self):
        with self.lock:
            return plain(self._batch or dict(version=VERSION, segments=[], message="尚无采集批次"))

    def close(self):
        self.disconnect()


def create_app(controller: CaptureController | None = None):
    controller = controller or CaptureController()

    @asynccontextmanager
    async def lifespan(app):
        yield
        controller.close()

    app = FastAPI(title="WiFi CSI 采集与质量检查", version=VERSION, lifespan=lifespan)
    app.state.controller = controller

    def run(call, *args):
        try:
            return call(*args)
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except OSError as exc:
            raise HTTPException(503, f"文件或设备操作失败：{exc}") from exc

    @app.get("/")
    def index():
        path = HERE / "capture_panel.html"
        if not path.exists():
            raise HTTPException(503, "采集面板HTML尚未就绪")
        return FileResponse(path)

    @app.get("/api/ports")
    def ports():
        from serial.tools import list_ports
        return dict(ports=[dict(device=p.device, description=p.description)
                           for p in list_ports.comports()], default_port="COM12", default_baud=921600)

    @app.get("/api/state")
    def state():
        return controller.snapshot()

    @app.post("/api/connect")
    def connect(request: ConnectIn):
        return run(controller.connect, request)

    @app.post("/api/disconnect")
    def disconnect():
        return run(controller.disconnect)

    @app.post("/api/start")
    def start(request: StartIn):
        return run(controller.start, request)

    @app.post("/api/stop")
    def stop():
        controller._baseline_cancel.set()
        return run(controller.stop)

    @app.post("/api/baseline")
    def baseline(request: BaselineIn):
        context = {k: getattr(request, k) for k in ("room", "position", "height_cm", "distance_m")}
        return run(controller.start_baseline, request.seconds, request.prepare_seconds, context)

    @app.post("/api/review")
    def review(request: ReviewIn):
        return run(controller.review, request)

    @app.get("/api/export")
    def export():
        data = json.dumps(controller.export(), ensure_ascii=False, indent=2).encode("utf-8")
        return Response(data, media_type="application/json",
                        headers={"Content-Disposition": 'attachment; filename="capture_manifest.json"'})

    return app


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1", choices=["127.0.0.1", "localhost", "::1"])
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--output-root", "--data-dir", dest="data_dir", default=None,
                        help="采集输出根目录（默认 tools/raw/capture）；--data-dir 为兼容别名")
    parser.add_argument("--demo", action="store_true", help="仅连接隔离演示流，不自动开始动作采集")
    args = parser.parse_args()
    controller = CaptureController(args.data_dir)
    if args.demo:
        controller.connect(ConnectIn(demo=True))
    import uvicorn
    uvicorn.run(create_app(controller), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
