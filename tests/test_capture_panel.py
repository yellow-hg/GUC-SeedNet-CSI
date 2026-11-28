# -*- coding: utf-8 -*-
"""Exercise persistence and real/demo boundaries with isolated data directories."""
import csv
import json
from pathlib import Path
import sys
import threading
import time

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "csi_firmware" / "tools"))
from capture_panel import CaptureController, create_app


def payload(**overrides):
    value = dict(subject="S01", room="room_A", position="P1", session="day1",
                 label="walk", segments=1, seconds=0.3, prepare_seconds=0,
                 gap_seconds=0, height_cm=75, distance_m=2.5, operator="collector")
    value.update(overrides)
    return value


def wait_for(client, predicate, timeout=6):
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        state = client.get("/api/state").json()
        if predicate(state):
            return state
        time.sleep(0.015)
    raise AssertionError(client.get("/api/state").json())


@pytest.fixture
def panel(tmp_path):
    controller = CaptureController(tmp_path / "collections")
    with TestClient(create_app(controller)) as client:
        yield client, controller


def connect_demo(client):
    response = client.post("/api/connect", json={"demo": True})
    assert response.status_code == 200, response.text


def test_demo_review_can_never_create_training_data_and_csv_is_lossless(panel):
    client, _ = panel
    connect_demo(client)
    assert client.get("/api/state").json()["capture"]["phase"] == "idle"
    assert client.post("/api/start", json=payload()).status_code == 200
    state = wait_for(client, lambda s: s["capture"]["phase"] in {"complete", "error"})
    assert state["app"] == "watchman-capture"
    segment = state["segments"][-1]
    assert segment["source"] == "demo" and segment["eligible"] is False
    assert "DEMO_" in segment["csv_path"]
    assert segment["frame_count"] > 5
    result = client.post("/api/review", json={"segment_id": segment["id"], "review": "confirmed"})
    assert result.status_code == 200
    assert result.json()["segment"]["eligible"] is False
    sidecar = json.loads(Path(segment["sidecar_path"]).read_text(encoding="utf-8"))
    assert sidecar["meta"]["height_cm"] == 75
    assert sidecar["review"] == "confirmed" and sidecar["eligible"] is False
    assert sidecar["stats"]["byte_lengths"]["128"] > 0
    with Path(segment["csv_path"]).open(newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert all(len(row) == 132 and row[3] == "64" for row in rows)
    assert int(rows[0][0]) == 0 and float(rows[0][1]) >= 0
    assert [float(row[1]) for row in rows] == sorted(float(row[1]) for row in rows)
    exported = client.get("/api/export").json()
    assert exported["source"] == "demo"
    assert exported["segments"][0]["eligible"] is False


def test_stop_saves_partial_as_failed_and_does_not_record_remaining_attempts(panel):
    client, _ = panel
    connect_demo(client)
    assert client.post("/api/start", json=payload(seconds=3, segments=3)).status_code == 200
    wait_for(client, lambda s: s["capture"]["phase"] == "recording")
    time.sleep(0.08)
    assert client.post("/api/stop", json={}).status_code == 200
    state = wait_for(client, lambda s: s["capture"]["phase"] == "stopped")
    assert len(state["segments"]) == 1
    item = state["segments"][0]
    assert item["quality"]["status"] == "fail" and item["eligible"] is False
    assert item["stats"]["cancelled"] is True
    assert item["duration_seconds"] < 3
    assert Path(item["csv_path"]).exists()


def test_preparation_cancel_creates_no_fake_segment(panel):
    client, _ = panel
    connect_demo(client)
    client.post("/api/start", json=payload(prepare_seconds=3))
    wait_for(client, lambda s: s["capture"]["phase"] == "preparing")
    client.post("/api/stop", json={})
    assert client.get("/api/state").json()["segments"] == []


def test_new_batch_never_overwrites_old_data_and_restart_restores_reviews(tmp_path):
    root = tmp_path / "collections"
    with TestClient(create_app(CaptureController(root))) as client:
        connect_demo(client)
        client.post("/api/start", json=payload())
        first = wait_for(client, lambda s: len(s["segments"]) == 1 and s["capture"]["phase"] in {"complete", "error"})["segments"][0]
        original = Path(first["csv_path"]).read_bytes()
        client.post("/api/review", json={"segment_id": first["id"], "review": "excluded", "note": "动作未对齐"})
        assert client.post("/api/start", json=payload()).status_code == 200
        state = wait_for(client, lambda s: len(s["segments"]) == 2 and s["capture"]["phase"] in {"complete", "error"})
        assert first["csv_path"] != state["segments"][1]["csv_path"]
        assert Path(first["csv_path"]).read_bytes() == original
    restored = CaptureController(root)
    state = restored.snapshot()
    assert len(state["segments"]) == 2
    assert state["segments"][0]["review"] == "excluded"
    assert state["segments"][0]["review_note"] == "动作未对齐"
    assert not any(s["eligible"] for s in state["segments"])
    restored.close()


@pytest.mark.parametrize("bad", ["../escape", "a/b", "a\\b", "..", "CON", "NUL.txt", "a:b"])
def test_metadata_cannot_traverse_output_root(panel, bad):
    client, _ = panel
    connect_demo(client)
    response = client.post("/api/start", json=payload(subject=bad))
    assert response.status_code == 422
    assert client.get("/api/state").json()["segments"] == []


def test_baseline_waits_for_operator_and_blocks_recording(panel):
    client, _ = panel
    connect_demo(client)
    assert client.post("/api/baseline", json={"seconds": 0.25, "prepare_seconds": 0.2}).status_code == 200
    state = client.get("/api/state").json()
    assert state["baseline"]["phase"] == "preparing"
    assert client.post("/api/start", json=payload()).status_code == 409
    assert client.post("/api/connect", json={"demo": True}).status_code == 409
    state = wait_for(client, lambda s: s["baseline"]["phase"] in {"complete", "error"})
    assert state["segments"] == []
    assert state["baseline"]["frames"] > 5
    assert state["baseline"]["eligible"] is False


def test_invalid_lengths_are_not_repaired_and_no_data_capture_is_recorded_failed(panel):
    client, controller = panel
    # Inject a controlled serial connection without touching physical hardware.
    with controller.lock:
        controller.connection.update(connected=True, source="serial", port="FAKE")
    assert client.post("/api/start", json=payload(seconds=0.15, segments=3)).status_code == 200
    wait_for(client, lambda s: s["capture"]["phase"] == "recording")
    controller.feed_line("CSI,-55,4,01020304")
    controller.feed_line("CSI,-55,128,00")
    state = wait_for(client, lambda s: s["capture"]["phase"] == "error")
    item = state["segments"][0]
    assert len(state["segments"]) == 1
    assert item["frame_count"] == 0 and item["quality"]["status"] == "fail"
    assert item["stats"]["wrong_length_lines"] == 1
    assert item["stats"]["malformed_lines"] == 1
    assert Path(item["csv_path"]).read_text() == ""
    assert client.post("/api/review", json={"segment_id": item["id"], "review": "confirmed"}).json()["segment"]["eligible"] is False


def test_serial_disconnect_saves_partial_with_transport_error(panel):
    client, controller = panel
    with controller.lock:
        controller.connection.update(connected=True, source="serial", port="FAKE")
    client.post("/api/start", json=payload(seconds=3))
    wait_for(client, lambda s: s["capture"]["phase"] == "recording")
    controller.feed_line("CSI,-55,128," + "0102" * 64)
    controller._transport_failed(OSError("device unplugged"))
    state = wait_for(client, lambda s: s["capture"]["phase"] == "error")
    assert state["connection"]["connected"] is False
    assert state["segments"][0]["stats"]["transport_error"]
    assert state["segments"][0]["quality"]["status"] == "fail"


def test_serial_quality_pass_requires_manual_review_before_eligible(panel):
    client, controller = panel
    with controller.lock:
        controller.connection.update(connected=True, source="serial", port="FAKE")
    done = threading.Event()

    def frames():
        counter = 0
        while not done.is_set():
            # Vary two full-strength signed I/Q values without padding or clipping.
            payload_hex = ("1214" if counter % 2 else "1412") * 64
            controller.feed_line("CSI,-55,128," + payload_hex)
            counter += 1
            time.sleep(0.005)

    feeder = threading.Thread(target=frames)
    feeder.start()
    try:
        client.post("/api/start", json=payload(seconds=0.3))
        state = wait_for(client, lambda s: s["capture"]["phase"] in {"complete", "error"})
    finally:
        done.set(); feeder.join()
    item = state["segments"][0]
    assert item["quality"]["status"] == "pass", item["quality"]
    assert item["eligible"] is False and item["review"] == "pending"
    reviewed = client.post("/api/review", json={"segment_id": item["id"], "review": "confirmed"}).json()["segment"]
    assert reviewed["eligible"] is True
    excluded = client.post("/api/review", json={"segment_id": item["id"], "review": "excluded"}).json()["segment"]
    assert excluded["eligible"] is False


def test_baseline_context_change_invalidates_reference(panel):
    client, _ = panel
    connect_demo(client)
    request = dict(seconds=0.25, prepare_seconds=0, room="room_A", position="P1",
                   height_cm=75, distance_m=2.5)
    client.post("/api/baseline", json=request)
    state = wait_for(client, lambda s: s["baseline"]["phase"] in {"complete", "error"})
    assert state["baseline"]["valid"] is True, state["baseline"]
    assert client.post("/api/start", json=payload(position="P2")).status_code == 200
    state = wait_for(client, lambda s: s["capture"]["phase"] in {"complete", "error"})
    assert state["baseline"]["valid"] is False
    assert state["segments"][-1]["baseline_path"] is None


def test_demo_transport_runs_at_usable_rate_with_actual_host_timestamps(panel):
    client, _ = panel
    connect_demo(client)
    client.post("/api/start", json=payload(seconds=2))
    state = wait_for(client, lambda s: s["capture"]["phase"] in {"complete", "error"})
    item = state["segments"][-1]
    assert item["quality"]["metrics"]["sampling_hz"] >= 150, item["quality"]
    assert item["quality"]["status"] == "pass", item["quality"]
    assert item["eligible"] is False


@pytest.mark.parametrize("flag", ["--output-root", "--data-dir"])
def test_cli_output_root_and_compatibility_alias_select_same_directory(tmp_path, monkeypatch, flag):
    import capture_panel
    import uvicorn

    root = tmp_path / "capture output"
    observed = []
    monkeypatch.setattr(sys, "argv", ["capture_panel.py", flag, str(root)])

    def fake_run(app, **kwargs):
        observed.append((app.state.controller.data_dir, kwargs))
        assert app.state.controller.snapshot()["capture"]["phase"] == "idle"
        app.state.controller.close()

    monkeypatch.setattr(uvicorn, "run", fake_run)
    capture_panel.main()
    assert observed == [(root.resolve(), {"host": "127.0.0.1", "port": 8765})]
