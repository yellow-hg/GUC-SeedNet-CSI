# -*- coding: utf-8 -*-
r"""
tests/test_api_contract.py —— REST 隐私契约测试（pytest）

验的是"接口边界"而不是模型精度：
  1. `POST /predict` 响应键集合 ⊆ PUBLIC_FIELDS 白名单；
  2. `embedding` / `probs` / `coherence` 不得出现在默认响应里；
  3. `GET /api/state` 字段集合固定（同样走白名单）；
  4. Pydantic 响应模型字段 == 白名单（框架层强制过滤）；
  5. `?debug=1` 只能在本机拿到内部字段；
  6. 见证链 payload 不含 embedding/probs。

不需要真板子、不需要真实模型：用 FakeWM 注入 `seed_api._state["wm"]`，
数据目录用 tmp（`WATCHMAN_DATA_DIR`），不污染生产 chain.db。

运行：python -m pytest tests/ -q
"""
import ast
import json
import os
import sys
import tempfile

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEED = os.path.join(ROOT, "watchman_seed")
sys.path.insert(0, SEED)

# 必须在 import seed_core / seed_api 之前把数据目录指到临时目录
_TMP = tempfile.mkdtemp(prefix="watchman_api_test_")
os.environ["WATCHMAN_DATA_DIR"] = _TMP
os.environ["WATCHMAN_STATE_FILE"] = os.path.join(_TMP, "live_state.json")

from fastapi.testclient import TestClient          # noqa: E402

import seed_api                                    # noqa: E402

PUBLIC = set(seed_api.PUBLIC_FIELDS)
INTERNAL = {"embedding", "probs", "coherence", "fall_alarm", "fps"}


class FakeWM:
    """最小可用假模型：输出与 DualWatchman.predict 同构（含内部字段）。"""
    dev = "cpu"
    T = 1.0
    arch = "fake"

    def predict(self, amp):
        return {
            "presence": True, "amp_mean": 7.2, "ratio": 0.79,
            "activity": "行走", "conf": 0.83,
            "probs": {"无人": 0.01, "行走": 0.83, "跑步": 0.02, "转身": 0.02,
                      "跳跃": 0.02, "挥手": 0.02, "蹲下": 0.02,
                      "跌倒": 0.03, "坐着": 0.03},
            "embedding": [0.01] * 128,
            "coherence": {"score": 0.9, "accept": True,
                          "outlier_ratio": 0.01, "jump_ratio": 1.0},
            "drift": 0.02, "abstain": False,
            "final_activity": "行走",
            "cross_activity": "行走", "cross_conf": 0.72,
            "agreement": True, "fall_state": "NONE",
            "fall_alarm": False, "fall_alarm_confirmed": False,
            "route": "dual",
        }


AMP = [[7.0 + 0.01 * (i % 7) for _ in range(64)] for i in range(200)]


@pytest.fixture(scope="module")
def client():
    seed_api._state["wm"] = FakeWM()
    seed_api._state["chain"] = None
    seed_api._state["store"] = None
    with TestClient(seed_api.app) as c:
        yield c


def test_public_fields_constant():
    expected = {"ts", "presence", "final_activity", "conf", "abstain",
                "fall_state", "drift", "route", "amp_mean", "ratio",
                "agreement", "cross_activity", "cross_conf",
                "votes", "probs9"}
    assert PUBLIC == expected
    assert not (PUBLIC & INTERNAL)


def test_response_models_match_whitelist():
    assert set(seed_api.PredictOut.model_fields) == PUBLIC
    assert set(seed_api.StateOut.model_fields) == PUBLIC


def test_openapi_schema_whitelist(client):
    spec = client.get("/openapi.json").json()
    props = spec["components"]["schemas"]["PredictOut"]["properties"]
    assert set(props) == PUBLIC, "PredictOut 的 OpenAPI 字段必须与白名单一致"
    assert "debug" not in props


def test_predict_keys_subset_of_whitelist(client):
    r = client.post("/predict", json={"amp": AMP})
    assert r.status_code == 200
    body = r.json()
    assert set(body) <= PUBLIC, f"越界字段: {set(body) - PUBLIC}"
    # 核心字段确实存在（不是空壳）
    assert body["final_activity"] == "行走"
    assert body["presence"] is True
    assert body["route"] == "dual"
    assert body["ts"]


def test_predict_hides_internal_fields(client):
    body = client.post("/predict", json={"amp": AMP}).json()
    for k in ("embedding", "probs", "coherence"):
        assert k not in body, f"内部字段 {k} 泄漏到响应体"
    assert "debug" not in body


def test_state_keys_subset_of_whitelist(client):
    body = client.get("/api/state").json()
    assert set(body) <= PUBLIC, f"/api/state 越界字段: {set(body) - PUBLIC}"
    for k in ("embedding", "probs", "coherence"):
        assert k not in body


def test_debug_only_local_and_gated(client):
    # 默认不带 debug
    assert "debug" not in client.post("/predict", json={"amp": AMP}).json()
    # 本机（TestClient 的 client.host == testclient，在 LOCAL_HOSTS 白名单内）debug 才给内部字段
    body = client.post("/predict?debug=1", json={"amp": AMP}).json()
    assert "debug" in body
    assert "embedding" in body["debug"]
    assert "probs" in body["debug"]
    # 公开字段仍在
    assert set(body) - {"debug"} <= PUBLIC


def test_state_debug_contains_internal(client):
    client.post("/predict", json={"amp": AMP})            # 写入 live_state
    body = client.get("/api/state?debug=1").json()
    assert "debug" in body
    assert "probs" in body["debug"] or "embedding" in body["debug"]


def test_chain_payload_has_no_embedding(client):
    chain = seed_api.get_chain()
    rows = []
    con = chain.db
    import sqlite3
    c = sqlite3.connect(con)
    try:
        rows = [p for (p,) in c.execute("SELECT payload FROM events")]
    finally:
        c.close()
    assert rows, "链上应有事件"
    blob = "\n".join(rows)
    assert "embedding" not in blob
    assert "probs" not in blob


def test_api_uses_response_model_decorators():
    """静态检查：两个公开端点必须声明 response_model（防止有人改回去）。"""
    src = open(os.path.join(SEED, "seed_api.py"), encoding="utf-8").read()
    tree = ast.parse(src)
    found = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in node.decorator_list:
                if isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute):
                    if dec.func.attr in ("get", "post") and dec.args:
                        path = dec.args[0].value if isinstance(dec.args[0], ast.Constant) else None
                        if path in ("/predict", "/api/state"):
                            kw = {k.arg: k.value for k in dec.keywords}
                            found[path] = "response_model" in kw
    assert found.get("/predict") is True, "/predict 必须声明 response_model"
    assert found.get("/api/state") is True, "/api/state 必须声明 response_model"
