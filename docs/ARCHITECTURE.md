# 系统架构

> 本文是架构的公开版摘要；实现细节以代码为准。

<div align="center">
  <img src="../.github/assets/architecture.svg" alt="五层架构" width="100%" />
</div>


## 1. 分层

| 层 | 职责 | 位置 |
|---|---|---|
| ① 采集 | TX 板 STA 200 Hz 单播，RX 板 SoftAP 接收 CSI 回调，UART 921600 输出 `CSI,<rssi>,<len>,<hex>` | `csi_firmware/csi_tx/`、`csi_firmware/csi_rx/` |
| ② 预处理 | I/Q → 幅度 `[T, 64]`；2× 块平均 200→100 Hz；200 帧窗（2 s）；逐时刻功率归一化 | `csi_firmware/tools/csi_io.py`、`unified_dataset.py` |
| ③ 模型 | SeedNet / CSICNN：9 类动作 + presence + 128 维嵌入；温度校准、拒识阈值、质心漂移 | `csi_firmware/tools/seednet_model.py`、`cnn_model.py`；`watchman_seed/seed_core.py` |
| ④ 服务 | REST（`/predict`、`/api/state`、`/health`、`/chain/*`）、MCP 工具、见证链（哈希链）、向量库 kNN | `watchman_seed/seed_api.py`、`seed_mcp.py`、`seed_core.py` |
| ⑤ 客户端 | PWA、Flutter App、微信小程序 | `app/` |
| ⑥ 部署 | PC 脚本、树莓派 5（4 个 systemd 服务 + 看门狗 + MQTT） | `deploy/pc/`、`deploy/raspi/` |
| ⑦ 运维 | 自学习闭环：采样、自动标注、漂移监控、模型注册、夜间重训 | `learning/` |

## 2. 一次判定怎么产生

```text
串口帧 ──► 原始帧环形缓冲(400 @200Hz)
        ──► 2× 块平均 → 200 帧窗 @100Hz
        ──► 逐时刻功率归一化 → [1,1,64,200]
        ──► ONNX / torch 前向 → act_prob(9) + embed(128)
        ──► 幅度闸门：amp_mean / baseline < 0.88 → 有人
        ──► 动作 = argmax(act)；置信度 < 阈值 → 「不确定」（拒识）
        ──► 跌倒 = 有人 ∧ 动作=跌倒 ∧ 置信度 ≥ 0.5
        ──► 写见证链（哈希链）→ REST/MQTT/PWA
```

设计要点：

- **拒识优先于猜**：置信度不足或 OOD 护栏触发时输出「不确定」，而不是硬给一个类别。
- **接口白名单**：`/predict` 与 `/api/state` 只返回白名单字段，embedding / probs / 相干性不对外（由 `tests/` 守护）。
- **见证链**：事件哈希链，能检测本地篡改（不能防 root 重建整链）。
- **可替换推理后端**：装了 torch 走三模型集成，没装自动降级纯 ONNX，契约不变。

## 3. 数据与模型的边界

- 训练/评测用数据**不入库**；仓库只带推理必需的小权重。
- 新增数据必须经过采集台的质量判定与人工标签复核，才进入候选训练集。
- 任何新数字先进 `docs/RESULTS.md`，再进文档。

## 4. 扩展点

| 想做什么 | 改哪里 |
|---|---|
| 换模型 | `csi_firmware/tools/seednet_model.py` + `parity_onnx.py` 对拍 |
| 加动作类别 | `csi_firmware/tools/config.py` 的 `UNIFIED_CN` 与 `N_CLASS`，重训 + 更新契约测试 |
| 加部署形态 | `deploy/` 新建子目录，复用 `watchman_seed` 的 REST 契约 |
| 加客户端 | `app/` 下新建，遵循 `/api/state` 白名单 |
