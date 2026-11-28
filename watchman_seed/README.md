# 守望 Seed 平台（P1 骨架）

WiFi CSI 人体感知 → 感知服务 → 向量记忆 → 见证链 → MCP 代理

## 组件

| 文件 | 作用 |
|---|---|
| `seed_core.py` | 见证链（sqlite 哈希链）+ 向量库（npz + kNN）+ 推理封装（super2wh 全能王） |
| `seed_api.py`  | FastAPI REST 服务（默认 127.0.0.1:8321） |
| `seed_mcp.py`  | MCP 工具服务器（stdio），可注册进 DeepSeek Harness 等宿主 |
| `selftest.py`  | 端到端自测（合成窗，不需要真板子） |

## 运行（用 GPU venv）

```bat
:: 自测
<repo>\.venv-gpu\Scripts\python.exe selftest.py

:: REST 服务（/docs 交互文档）
<repo>\.venv-gpu\Scripts\python.exe -m uvicorn seed_api:app --host 127.0.0.1 --port 8321

:: MCP 工具（宿主配置里）
command: <repo>\.venv-gpu\Scripts\python.exe
args:    <repo>\watchman_seed\seed_mcp.py
```

## MCP 工具清单

| 工具 | 说明 |
|---|---|
| `get_status` | 平台状态（模型/设备/向量数/链完整性） |
| `sense_window` | CSI 幅度窗 [T,K] → 存在 + 9 类动作 + 置信度 + 跌倒告警 |
| `search_similar` | 嵌入 kNN 相似历史检索 |
| `add_event` / `verify_chain` | 见证链追加 / 完整性校验 |
| `check_drift` | 漂移检测（需先入库 label=基线 的空房间样本） |

## 接口要点

- 存在闸门：幅度均值 / 基线(9.25) < 0.88 → 有人（交接文档口径）
- 嵌入：CSICNN 的 80 维特征（供 kNN / 漂移）
- 跌倒告警自动写入见证链
- 数据目录：`data/`（chain.db + vectors.npz）

## P2 待办

呼吸/心率模块（静止段补采 30 分钟）· 漂移告警规则引擎 · 看板 UI · 串口实时 ingest
