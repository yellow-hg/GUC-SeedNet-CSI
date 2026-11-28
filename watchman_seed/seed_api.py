# -*- coding: utf-8 -*-
r"""
守望 Seed 平台 · FastAPI 服务
启动:  F:\newwork\.venv-gpu\Scripts\python.exe -m uvicorn seed_api:app --host 127.0.0.1 --port 8321
文档:  http://127.0.0.1:8321/docs

隐私边界（2026-11-15 加固）
  * `POST /predict` 只返回**白名单字段**（PUBLIC_FIELDS），由 Pydantic 响应模型
    `PredictOut` 在框架层强制过滤；`embedding` / `probs` / `coherence` 一律不出响应体。
  * 调试需要完整内部字段时：`?debug=1`，且仅接受本机回环地址（127.0.0.1 / ::1）。
  * `GET /api/state` 同样走白名单；本机看板可用 `?debug=1` 取完整字段。
  * 内部状态（live_state / chain / vector store）仍保留全量，不上公网。
"""
import os
import sys
import re
import hashlib
import time
import json
import threading
import subprocess
from contextlib import asynccontextmanager
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from seed_core import (DualWatchman, WitnessChain, VectorStore, MODEL_PATH,
                       DATA_DIR, TOOLS)
import live_state
import notify
import rooms
from alert_manager import AlertManager

_alerts = AlertManager()
_CAL = {"proc": None, "started": None,
        "log": os.path.join(DATA_DIR, "calibrate.log")}

# --------------------------------------------------------------------------
# 对外字段白名单（唯一真源；测试与 run_all_checks 都读这里）
# --------------------------------------------------------------------------
PUBLIC_FIELDS = [
    "ts", "presence", "final_activity", "conf", "abstain", "fall_state",
    "drift", "route", "amp_mean", "ratio", "agreement",
    "cross_activity", "cross_conf",
    # 三模型集成的对外契约字段（2026-11-19）
    "votes", "probs9",
]

# 只允许本机访问的调试字段（永不进入默认响应）
DEBUG_ONLY_FIELDS = [
    "activity", "probs", "coherence", "embedding", "fall_alarm",
    "fall_alarm_confirmed", "time", "fps", "win_seconds", "raw_fps",
    "vector_id",
]
LOCAL_HOSTS = {"127.0.0.1", "::1", "localhost", "testclient"}


class PredictOut(BaseModel):
    """公开响应模型：越界字段在 FastAPI 序列化层就被丢弃。"""
    ts: Optional[str] = None
    presence: Optional[bool] = None
    final_activity: Optional[str] = None
    conf: Optional[float] = None
    abstain: Optional[bool] = None
    fall_state: Optional[str] = None
    drift: Optional[float] = None
    route: Optional[str] = None
    amp_mean: Optional[float] = None
    ratio: Optional[float] = None
    agreement: Optional[float] = None
    votes: Optional[list] = None
    probs9: Optional[dict] = None
    cross_activity: Optional[str] = None
    cross_conf: Optional[float] = None


class StateOut(PredictOut):
    """GET /api/state 的公开响应模型（与 /predict 同一白名单）。"""


# --------------------------------------------------------------------------
# 惰性单例：import 本模块不再加载模型/打开数据库（测试可注入假实现）
# --------------------------------------------------------------------------
_state = {"wm": None, "chain": None, "store": None}


def get_wm():
    if _state["wm"] is None:
        _state["wm"] = DualWatchman()
    return _state["wm"]


def get_chain():
    if _state["chain"] is None:
        _state["chain"] = WitnessChain()
    return _state["chain"]


def get_store():
    if _state["store"] is None:
        _state["store"] = VectorStore()
    return _state["store"]


@asynccontextmanager
async def lifespan(_app):
    ch = get_chain()
    try:
        wm = get_wm()
        dev = getattr(wm, "dev", "unknown")
    except Exception as exc:                       # 模型缺失不阻断服务启动
        dev = "unknown"
        print("[seed_api] 模型加载失败，平台以受限模式启动:", exc)
    ch.add("service_start", {"model": os.path.basename(MODEL_PATH),
                             "device": dev, "route": "dual"})
    yield


app = FastAPI(title="守望 Seed 平台", version="0.3.0", lifespan=lifespan)

# --- CORS：供 PWA（app/，可部署在任意静态端口/局域网主机）跨源读取 ---
# 只开放白名单端点所需的 GET/POST/OPTIONS；不含凭证，默认 * 仅用于本地/内网演示。
# 生产可设 WATCHMAN_CORS_ORIGINS="http://192.168.1.10:8080,https://app.example.com"
_CORS_ORIGINS = [o.strip() for o in
                 os.environ.get("WATCHMAN_CORS_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_CORS_ORIGINS or ["*"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
    max_age=86400,
)
INDEX = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "static", "index.html")


def _is_local(request: Optional[Request]) -> bool:
    if request is None or request.client is None:
        return False
    return request.client.host in LOCAL_HOSTS


def _public(r: dict) -> dict:
    """从内部预测字典裁剪出白名单字段；缺失字段补 None。"""
    out = {k: r.get(k) for k in PUBLIC_FIELDS}
    if not out.get("ts"):
        out["ts"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    # 兼容旧字段名：action -> final_activity
    if out.get("final_activity") is None and r.get("activity") is not None:
        out["final_activity"] = r.get("activity")
    return out


def _debug_block(r: dict) -> dict:
    """仅本机 debug 时附带的内部字段（不进生产响应）。"""
    return {k: r.get(k) for k in DEBUG_ONLY_FIELDS if r.get(k) is not None}


# ---- 演示数据线程（SEED_DEMO=1 时启动；接真板子时用 serial_ingest 替代）----
def _demo_loop():
    import collections
    rng = np.random.default_rng(3)
    t = 0
    SCENARIOS = [("有人·走动", 6.5, 0.30, 0.25), ("有人·坐姿", 7.2, 0.10, 0.25),
                 ("空房间", 9.25, 0.05, 0.25), ("有人·走动", 6.5, 0.30, 0.25)]
    buf = collections.deque(maxlen=200)
    while True:
        scen, base, amp_mod, period = SCENARIOS[(t // 200) % len(SCENARIOS)]
        f = (base + amp_mod * np.sin(2 * np.pi * t / (period * 50))
             + rng.normal(0, 0.15, 64)).astype(np.float32)
        t += 1
        buf.append(f)
        if len(buf) == 200 and t % 100 == 0:
            try:
                live_state.update(get_wm().predict(np.stack(buf)))
            except Exception as e:
                print("[demo]", e)
        time.sleep(0.02)


if os.environ.get("SEED_DEMO") == "1":
    threading.Thread(target=_demo_loop, daemon=True).start()


@app.get("/")
def root():
    """实时看板页面"""
    return FileResponse(INDEX)


def _state_file() -> str:
    # 测试可用环境变量指向临时文件；生产默认 watchman_seed/data/live_state.json
    return os.environ.get(
        "WATCHMAN_STATE_FILE",
        os.path.join(DATA_DIR, "live_state.json"))


@app.get("/api/state", response_model=StateOut)
def api_state(request: Request, room: Optional[str] = None,
              debug: int = Query(0, ge=0, le=1)):
    """看板轮询：白名单字段；多房间用 ?room=<房间名>；本机 ?debug=1 才带内部字段。"""
    raw = None
    if room:
        try:
            raw = rooms.read_state(room)
        except Exception:
            raw = None
    if raw is None:
        sf = _state_file()
        try:
            if os.path.exists(sf):
                # 必须用 with：句柄不释放会让 serial_live 的 os.replace 报 WinError 5
                with open(sf, encoding="utf-8") as f:
                    raw = json.load(f)
        except Exception:
            raw = None
    if raw is None:
        raw = live_state.get() or {}
    pub = _public(raw)
    if debug and _is_local(request):
        return JSONResponse(content={**pub, "debug": _debug_block(raw)})
    return pub


class AmpIn(BaseModel):
    amp: list                    # [T, K] 幅度窗（原始幅度）
    label: Optional[str] = None  # 可选：已知标签（入库用）
    store: bool = False          # 是否把嵌入存入向量库
    room: str = "主卧"           # 多房间：状态写 data/rooms/<room>.json


class SearchIn(BaseModel):
    amp: list
    k: int = 5


class EventIn(BaseModel):
    kind: str
    payload: dict = {}


def _calibration_info():
    """现场校准状态：模型为 seednet_onsite.pth 且存在校准记录时 calibrated=True。"""
    if os.path.basename(MODEL_PATH) != "seednet_onsite.pth":
        return False, None, None
    raw_dir = os.path.dirname(MODEL_PATH)
    rec = os.path.join(raw_dir, "deploy_calibration.json")
    try:
        with open(rec, encoding="utf-8") as f:
            d = json.load(f)
        return True, d.get("time"), d.get("session")
    except Exception:
        return True, None, None


@app.get("/health")
def health():
    ch = get_chain()
    st = get_store()
    wm = None
    # 推理后端信息：由串口进程写 data/backend_info.json（Pi 上 API 不加载 torch 模型）
    binfo = None
    try:
        bp = os.path.join(DATA_DIR, "backend_info.json")
        if os.path.exists(bp):
            with open(bp, encoding="utf-8") as f:
                binfo = json.load(f)
    except Exception:
        binfo = None
    try:
        wm = get_wm()
    except Exception:
        pass
    calibrated, calibrated_at, calibration_session = _calibration_info()
    try:
        room_summary = rooms.summary()
    except Exception:
        room_summary = {"rooms": [], "calibrated": calibrated, "calibrated_at": calibrated_at}
    backend = (binfo or {}).get("backend") or ("torch" if wm is not None else None)
    ensemble = bool((binfo or {}).get("ensemble",
                                      getattr(wm, "ensemble_enabled", False)))
    capabilities = (binfo or {}).get("capabilities") or {
        "ensemble": ensemble, "votes": ensemble, "probs9": True}
    return {"status": "ok",
            "device": getattr(wm, "dev", (binfo or {}).get("device", "unknown")),
            "model": os.path.basename(MODEL_PATH),
            "backend": backend,
            "ensemble": ensemble,
            "capabilities": capabilities,
            "backend_updated": (binfo or {}).get("updated"),
            "backend_reason": (binfo or {}).get("reason"),
            "head": getattr(wm, "head", "default"),
            "head_acc": getattr(wm, "head_acc", None),
            "temperature": getattr(wm, "T", None),
            "calibrated": calibrated,
            "calibrated_at": calibrated_at,
            "calibration_session": calibration_session,
            "rooms": room_summary.get("rooms", []),
            "vectors": st.count(),
            "chain": ch.verify()}


@app.post("/predict", response_model=PredictOut)
def predict(b: AmpIn, request: Request, debug: int = Query(0, ge=0, le=1)):
    wm = get_wm()
    ch = get_chain()
    st = get_store()
    try:
        r = wm.predict(b.amp)
    except AssertionError as e:
        raise HTTPException(400, str(e))

    r["time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    live_state.update(r)                                  # 内部全量状态，不上公网
    try:
        rooms.write_state(b.room, r)                      # 多房间：每房间一份状态
    except Exception as e:
        print("[rooms] 写状态失败:", e)

    # 告警闭环：WATCH →(持续 60s) CONFIRMED →(再 60s 未处理) ESCALATED；同轮去重
    al = _alerts.update(r, b.room)
    if al.get("action") == "confirmed":
        ch.add("fall_alarm", {"amp_mean": r.get("amp_mean"),
                              "conf": r.get("conf"), "room": b.room})
        notify.notify_fall(r)
    elif al.get("action") == "escalated":
        ch.add("fall_escalation", {"room": b.room, "level": al.get("level"),
                                   "age_s": al.get("age_s")})
        notify.notify_escalation(b.room, {**r, **al})
    if b.store and r.get("embedding") is not None:
        r["vector_id"] = st.add(r["embedding"],
                                b.label or r.get("activity") or "unknown")
    ch.add("predict", {"activity": r.get("final_activity"),
                       "conf": r.get("conf"),
                       "presence": r.get("presence"),
                       "agreement": r.get("agreement"),
                       "head": r.get("head", "default"),
                       "ood_reason": r.get("ood_reason")})

    pub = _public(r)
    if debug and _is_local(request):
        # 只在本机调试时绕过响应模型；生产路径由 PredictOut 强制过滤
        return JSONResponse(content={**pub, "debug": _debug_block(r)})
    return pub


@app.post("/search")
def search(b: SearchIn):
    r = get_wm().predict(b.amp)
    return {"query": {"activity": r.get("activity"), "conf": r.get("conf")},
            "neighbors": get_store().search(r["embedding"], b.k)}


@app.get("/drift")
def drift():
    """需要先入库若干条 label=基线 的向量（空房间），再调用"""
    st = get_store()
    vec = st.vecs[-1] if st.count() else None
    if vec is None:
        raise HTTPException(400, "向量库为空")
    return st.drift(vec)


@app.post("/chain/event")
def add_event(b: EventIn):
    return get_chain().add(b.kind, b.payload)


@app.get("/chain/verify")
def verify_chain():
    return get_chain().verify()


@app.get("/chain/tail")
def chain_tail(n: int = 20):
    return get_chain().tail(n)


# ==========================================================================
# 产品化：多房间 / 告警状态 / 一键校准
# ==========================================================================
@app.get("/api/rooms")
def api_rooms():
    """房间列表 + 每房间校准/在线状态（看板顶部房间选择器数据源）。"""
    s = rooms.summary()
    return {"rooms": s.get("rooms", []),
            "calibrated": s.get("calibrated", False),
            "calibrated_at": s.get("calibrated_at")}


@app.get("/api/alerts")
def api_alerts(room: Optional[str] = None):
    """告警状态机快照：level ∈ NONE/WATCH/CONFIRMED/ESCALATED。"""
    return _alerts.status(room=room or rooms.default_room())


class AckIn(BaseModel):
    room: str = "主卧"
    operator: str = ""      # 护理员/家属署名（写入见证链，便于分派追溯）


@app.post("/alert/ack")
def alert_ack(b: AckIn):
    """人工确认（家属/护工点了"我知道了"）：停止升级，并写入见证链。"""
    al = _alerts.ack(b.room, operator=b.operator)
    try:
        get_chain().add("alert_ack", {"room": b.room, "operator": b.operator[:40]})
    except Exception:
        pass
    return al


@app.get("/api/export")
def api_export(room: Optional[str] = None, n: int = 500):
    """导出本机记录（事件链 + 房间状态），供机构做周报/审计；浏览器直接下载。"""
    data = {"exported_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "rooms": rooms.summary().get("rooms", []),
            "events": get_chain().tail(max(1, min(n, 2000)))}
    if room:
        data["room_state"] = rooms.read_state(room)
    payload = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
    from fastapi.responses import Response
    fname = f"watchman_export_{time.strftime('%Y%m%d_%H%M')}.json"
    return Response(content=payload, media_type="application/json; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{fname}"'})


def _cal_status():
    p = _CAL.get("proc")
    running = bool(p and p.poll() is None)
    out = {"running": running, "log": _CAL.get("log"),
           "started": _CAL.get("started")}
    if p is not None:
        out["returncode"] = p.poll()
    try:
        if os.path.exists(_CAL["log"]):
            with open(_CAL["log"], encoding="utf-8", errors="replace") as f:
                lines = f.readlines()
            out["log_tail"] = "".join(lines[-12:]).strip()
    except Exception:
        pass
    j = os.path.join(TOOLS, "raw", "deploy_calibration.dryrun.json")
    try:
        if os.path.exists(j):
            with open(j, encoding="utf-8") as f:
                d = json.load(f)
            out["result"] = {"time": d.get("time"), "k_requested": d.get("k_requested"),
                             "assertions": d.get("assertions"),
                             "before": d.get("before"), "after": d.get("after"),
                             "degrade": d.get("degrade"), "session": d.get("session")}
    except Exception:
        pass
    return out


@app.get("/api/calibrate/status")
def calibrate_status():
    return _cal_status()


@app.post("/api/calibrate")
def calibrate_start(request: Request, mode: str = "dry_run"):
    """一键校准（默认 dry-run 演示：用 P2 数据模拟，无板子也能看到全流程）。仅本机。"""
    if not _is_local(request):
        raise HTTPException(403, "校准只允许在本机触发")
    p = _CAL.get("proc")
    if p is not None and p.poll() is None:
        return {"ok": False, "running": True, "message": "已有校准任务在运行"}
    script = os.path.join(TOOLS, "deploy_calibrate.py")
    if not os.path.exists(script):
        raise HTTPException(500, f"未找到校准脚本: {script}")
    args = [sys.executable, script, "--dry-run"] if mode == "dry_run" else \
           [sys.executable, script]
    try:
        with open(_CAL["log"], "w", encoding="utf-8") as lf:
            proc = subprocess.Popen(args, cwd=TOOLS, stdout=lf,
                                    stderr=subprocess.STDOUT)
        _CAL["proc"] = proc
        _CAL["started"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    except Exception as e:
        raise HTTPException(500, f"无法启动校准: {e}")
    return {"ok": True, "running": True, "mode": mode, "pid": proc.pid}


# ==========================================================================
# 无硬件回放（/replay）：用已采集的 P03 66 段数据驱动，不依赖串口/板子
# ==========================================================================
REPLAY_ROOT = os.environ.get(
    "WATCHMAN_REPLAY_ROOT",
    os.path.join(TOOLS, "raw", "capture", "20261119"))
REPLAY_CACHE = os.path.join(DATA_DIR, "replay_cache")
REPLAY_HTML = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "static", "replay.html")
REPLAY_EVAL = os.path.join(TOOLS, "raw", "replay_head_eval.json")
LABEL_CN = {"empty": "无人", "sit": "坐着", "walk": "行走",
            "stand": "站立", "run": "跑步"}
WIN_FRAMES = 200


def _replay_manifest():
    """扫描 66 段；manifest 缓存到 data/replay_cache/manifest.json（按 mtime/size 失效）。"""
    import glob
    os.makedirs(REPLAY_CACHE, exist_ok=True)
    cache = os.path.join(REPLAY_CACHE, "manifest.json")
    files = sorted(glob.glob(os.path.join(REPLAY_ROOT, "**", "segment_*.csv"),
                             recursive=True))
    sig = "|".join("%s:%d" % (os.path.basename(f), os.path.getsize(f))
                   for f in files)
    sig = hashlib.sha1(sig.encode("utf-8")).hexdigest()
    if os.path.exists(cache):
        try:
            m = json.load(open(cache, encoding="utf-8"))
            if m.get("signature") == sig:
                return m["segments"]
        except Exception:
            pass
    segs = []
    for f in files:
        base = os.path.basename(f)
        mm = re.search(r"segment_\d+_([A-Za-z_]+)\.csv$", base)
        lab = (mm.group(1).lower() if mm else "unknown")
        try:
            with open(f, encoding="utf-8", errors="ignore") as fh:
                frames = max(0, sum(1 for _ in fh) - 1)
        except Exception:
            frames = 0
        rel = os.path.relpath(f, REPLAY_ROOT).replace("\\", "/")
        segs.append({
            "id": hashlib.sha1(rel.encode("utf-8")).hexdigest()[:12],
            "label": lab,
            "label_cn": LABEL_CN.get(lab, lab),
            "stem": base[:-4],
            "path": rel,
            "frames": frames,
            "duration_s": round(frames / 200.0, 2),
            "n_windows": frames // WIN_FRAMES,
        })
    segs.sort(key=lambda x: (["empty", "sit", "walk", "stand", "run"].index(x["label"])
                             if x["label"] in LABEL_CN else 9, x["stem"]))
    json.dump({"signature": sig, "segments": segs}, open(cache, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    return segs


def _replay_predict(rec):
    """逐窗预测（CPU 亦可）：raw 200 帧窗 → Watchman.predict（内部归一化）。"""
    cache = os.path.join(REPLAY_CACHE, rec["id"] + ".json")
    try:
        if os.path.getmtime(cache) > os.path.getmtime(
                os.path.join(REPLAY_ROOT, rec["path"])):
            return json.load(open(cache, encoding="utf-8"))
    except Exception:
        pass
    from csi_io import load_csi_csv
    ts, _rssi, amp, _phase = load_csi_csv(os.path.join(REPLAY_ROOT, rec["path"]))
    a = np.asarray(amp, np.float32)
    wm = get_wm()
    wins = []
    n = len(a) // WIN_FRAMES
    for k in range(n):
        w = a[k * WIN_FRAMES:(k + 1) * WIN_FRAMES]
        try:
            r = wm.predict(w)
        except Exception as e:
            wins.append({"i": k, "error": str(e)})
            continue
        probs = r.get("probs") or {}
        top = dict(sorted(probs.items(), key=lambda kv: -kv[1])[:4])
        wins.append({
            "i": k,
            "start_s": round(float(ts[k * WIN_FRAMES] - ts[0]), 3),
            "end_s": round(float(ts[min((k + 1) * WIN_FRAMES, len(ts) - 1)] - ts[0]), 3),
            "presence": bool(r.get("presence")),
            "activity": r.get("activity"),
            "final_activity": ("不确定" if r.get("abstain") else r.get("activity")),
            "conf": round(float(r.get("conf") or 0.0), 4),
            "abstain": bool(r.get("abstain")),
            "ood_reason": r.get("ood_reason") or [],
            "amp_mean": round(float(r.get("amp_mean") or 0.0), 3),
            "ratio": r.get("ratio"),
            "agreement": r.get("agreement"),
            "votes": r.get("votes"),
            "probs9": r.get("probs9"),
            "probs": top,
        })
    # 波形：逐帧幅度均值，抽稀到 ≤600 点
    trace = a.mean(axis=1)
    step = max(1, len(trace) // 600)
    xs = [round(float(ts[i] - ts[0]), 3) for i in range(0, len(trace), step)]
    ys = [round(float(trace[i]), 3) for i in range(0, len(trace), step)]
    out = {
        "id": rec["id"], "label": rec["label"], "label_cn": rec["label_cn"],
        "stem": rec["stem"], "frames": int(len(a)),
        "duration_s": round(float(ts[-1] - ts[0]), 2),
        "fps": round(float((len(ts) - 1) / max(ts[-1] - ts[0], 1e-6)), 1),
        "window_frames": WIN_FRAMES,
        "n_windows": len(wins), "path": rec["path"],
        "windows": wins,
        "amp_trace": {"x": xs, "y": ys},
    }
    json.dump(out, open(cache, "w", encoding="utf-8"), ensure_ascii=False)
    return out


@app.get("/replay")
def replay_page():
    """无硬件回放页（单文件 HTML，离线可用）。"""
    return FileResponse(REPLAY_HTML)


@app.get("/api/replay/segments")
def replay_segments():
    segs = _replay_manifest()
    return {"count": len(segs), "source": REPLAY_ROOT, "segments": segs,
            "labels": LABEL_CN}


@app.get("/api/replay/eval")
def replay_eval():
    try:
        return json.load(open(REPLAY_EVAL, encoding="utf-8"))
    except Exception as e:
        raise HTTPException(500, f"缺少现场头评估文件: {e}")


@app.get("/api/replay/segment/{sid}")
def replay_segment(sid: str):
    segs = _replay_manifest()
    rec = next((x for x in segs if x["id"] == sid), None)
    if rec is None:
        raise HTTPException(404, "segment not found")
    return _replay_predict(rec)

