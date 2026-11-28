# -*- coding: utf-8 -*-
r"""
rooms.py —— 多房间配置与状态（产品化：一主机管多个房间）

配置：watchman_seed/rooms.json（可用环境变量 WATCHMAN_ROOMS 指向其它文件）
      {
        "rooms": [
          {"name": "主卧",   "port": "COM12", "baseline": "csi_firmware/tools/raw/amp_baseline.json"},
          {"name": "卫生间", "port": "COM13", "baseline": "csi_firmware/tools/raw/amp_baseline_onsite.json"}
        ]
      }

状态：每个房间一个 JSON（data/rooms/<房间名>.json），由 serial_live / seed_api 写入；
      /api/state?room=主卧 读它；没有该文件时，第一个房间回落到 data/live_state.json（兼容旧单房间）。
"""
import os
import json
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("WATCHMAN_DATA_DIR") or os.path.join(HERE, "data")
ROOMS_JSON = os.environ.get("WATCHMAN_ROOMS") or os.path.join(HERE, "rooms.json")

DEFAULT_ROOMS = [
    {"name": "主卧", "port": "COM12",
     "baseline": r"csi_firmware\tools\raw\amp_baseline.json"},
]


def _safe(name: str) -> str:
    bad = '<>:"/\\|?*'
    return "".join("_" if c in bad else c for c in str(name)).strip() or "room"


def load_rooms():
    """返回房间列表；配置缺失/损坏时回落默认单房间。"""
    try:
        with open(ROOMS_JSON, encoding="utf-8") as f:
            cfg = json.load(f)
        rooms = cfg.get("rooms") if isinstance(cfg, dict) else cfg
        if isinstance(rooms, list) and rooms:
            out = []
            for r in rooms:
                if isinstance(r, str):
                    r = {"name": r}
                if not r.get("name"):
                    continue
                out.append({
                    "name": str(r["name"]),
                    "port": r.get("port") or "",
                    "baseline": r.get("baseline") or "",
                })
            if out:
                return out
    except Exception:
        pass
    return [dict(r) for r in DEFAULT_ROOMS]


def room_names():
    return [r["name"] for r in load_rooms()]


def default_room():
    return room_names()[0]


def get_room(name: str):
    for r in load_rooms():
        if r["name"] == name:
            return r
    return None


def state_path(name: str) -> str:
    d = os.path.join(DATA_DIR, "rooms")
    return os.path.join(d, _safe(name) + ".json")


def write_state(name: str, payload: dict):
    """原子写某房间状态（Windows 上先写 tmp 再 replace）。"""
    p = state_path(name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp"
    data = dict(payload)
    data.setdefault("room", name)
    data.setdefault("ts", time.strftime("%Y-%m-%dT%H:%M:%S"))
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    for i in range(3):
        try:
            os.replace(tmp, p)
            return p
        except PermissionError:
            if i == 2:
                raise
            time.sleep(0.05)
    return p


def read_state(name: str) -> dict:
    """读房间状态；第一个房间在没有独立状态时回落到全局 live_state.json。"""
    p = state_path(name)
    for cand in (p,):
        try:
            if os.path.exists(cand):
                with open(cand, encoding="utf-8") as f:
                    return json.load(f)
        except Exception:
            pass
    if name == default_room():
        legacy = os.path.join(DATA_DIR, "live_state.json")
        try:
            if os.path.exists(legacy):
                with open(legacy, encoding="utf-8") as f:
                    d = json.load(f)
                d.setdefault("room", name)
                return d
        except Exception:
            pass
    return {"room": name, "ts": None, "presence": None, "final_activity": None,
            "conf": None, "fall_state": "NONE", "drift": None}


def _age_s(p: str):
    try:
        return round(time.time() - os.path.getmtime(p), 1)
    except Exception:
        return None


def _calibrated_for(room: dict):
    """该房间是否已做现场校准：基线文件存在 + onsite 模型/校准记录存在。"""
    root = os.path.dirname(HERE)   # F:\newwork
    raw = os.path.join(root, "csi_firmware", "tools", "raw")
    baseline = room.get("baseline") or ""
    bpath = baseline if os.path.isabs(baseline) else os.path.join(root, baseline)
    onsite = os.path.join(raw, "seednet_onsite.pth")
    rec = os.path.join(raw, "deploy_calibration.json")
    calibrated = os.path.exists(onsite) and os.path.exists(rec)
    return calibrated, (bpath if os.path.exists(bpath) else None)


def summary():
    """给 /health 用：各房间状态汇总。"""
    out = []
    root = os.path.dirname(HERE)
    raw = os.path.join(root, "csi_firmware", "tools", "raw")
    onsite = os.path.exists(os.path.join(raw, "seednet_onsite.pth"))
    rec_path = os.path.join(raw, "deploy_calibration.json")
    rec = {}
    try:
        with open(rec_path, encoding="utf-8") as f:
            rec = json.load(f)
    except Exception:
        pass
    for r in load_rooms():
        st = read_state(r["name"])
        p = state_path(r["name"])
        age = _age_s(p)
        if age is None and r["name"] == default_room():
            age = _age_s(os.path.join(DATA_DIR, "live_state.json"))
        calibrated, baseline = _calibrated_for(r)
        out.append({
            "name": r["name"], "port": r.get("port", ""),
            "calibrated": bool(calibrated),
            "baseline": baseline,
            "state_age_s": age,
            "online": age is not None and age < 30,
            "fall_state": st.get("fall_state", "NONE"),
            "presence": st.get("presence"),
            "final_activity": st.get("final_activity"),
            "ts": st.get("ts"),
        })
    return {"rooms": out,
            "model": os.path.basename(os.environ.get("WATCHMAN_MODEL", "seednet_final.pth")),
            "calibrated_at": rec.get("time"),
            "calibrated": bool(onsite and rec)}


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(json.dumps(summary(), ensure_ascii=False, indent=2))
