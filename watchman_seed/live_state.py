# -*- coding: utf-8 -*-
"""实时状态共享：串口 ingest 写入，API/看板读取（线程安全）"""
import threading, time

_lock = threading.Lock()
_state = {
    "ts": None, "presence": None, "activity": None, "conf": None,
    "final_activity": None, "abstain": None, "agreement": None,
    "fall_state": "NONE", "drift": None, "coherence": None,
    "amp_mean": None, "ratio": None, "fps": 0.0,
    "alarms_24h": 0,
}


def update(r: dict, fps: float = 0.0):
    with _lock:
        _state.clear()
        _state.update(r)
        _state["ts"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        _state["fps"] = round(fps, 1)


def get() -> dict:
    with _lock:
        return dict(_state)
