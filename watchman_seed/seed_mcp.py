# -*- coding: utf-8 -*-
r"""
守望 Seed 平台 · MCP 工具服务器（stdio）
注册到 DeepSeek Harness / 任意 MCP 宿主：
  command: F:\newwork\.venv-gpu\Scripts\python.exe
  args:    F:\newwork\watchman_seed\seed_mcp.py
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mcp.server.fastmcp import FastMCP

from seed_core import DualWatchman, WitnessChain, VectorStore

mcp = FastMCP("watchman-seed")
wm = DualWatchman()
chain = WitnessChain()
store = VectorStore()

@mcp.tool()
def get_status() -> str:
    """守望 Seed 平台状态：模型/设备/向量库/见证链完整性"""
    v = chain.verify()
    return json.dumps({"device": wm.dev, "temperature": wm.T,
                       "vectors": store.count(),
                       "chain_ok": v["ok"], "chain_len": v["length"]},
                      ensure_ascii=False)

@mcp.tool()
def sense_window(amp: list[list[float]], store_vec: bool = False) -> str:
    """对一个 CSI 幅度窗 [T, K] 做感知：存在 + 9 类动作 + 置信度 + 跌倒告警"""
    r = wm.predict(amp)
    if store_vec:
        r["vector_id"] = store.add(r["embedding"], r["activity"])
    chain.add("sense", {"activity": r["activity"], "conf": r["conf"],
                        "presence": r["presence"]})
    return json.dumps({k: r[k] for k in
                       ("presence", "amp_mean", "ratio", "activity",
                        "conf", "fall_alarm")}, ensure_ascii=False)

@mcp.tool()
def search_similar(amp: list[list[float]], k: int = 5) -> str:
    """按当前 CSI 窗的嵌入向量，在历史库中做 kNN 相似检索"""
    r = wm.predict(amp)
    return json.dumps({"query_activity": r["activity"],
                       "neighbors": store.search(r["embedding"], k)},
                      ensure_ascii=False)

@mcp.tool()
def add_event(kind: str, note: str = "") -> str:
    """向见证链追加一条事件（防篡改日志）"""
    return json.dumps(chain.add(kind, {"note": note}), ensure_ascii=False)

@mcp.tool()
def verify_chain() -> str:
    """校验见证链完整性（重算全链哈希）"""
    return json.dumps(chain.verify(), ensure_ascii=False)

@mcp.tool()
def check_drift() -> str:
    """漂移检测：当前向量与基线向量的余弦距离（需要先入库 label=基线 的样本）"""
    if store.count() == 0:
        return json.dumps({"calibrated": False}, ensure_ascii=False)
    return json.dumps(store.drift(store.vecs[-1]), ensure_ascii=False)

if __name__ == "__main__":
    mcp.run()
