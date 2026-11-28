# 文档索引

> 第一次来建议按 ①→⑤ 读；只想跑代码直接看 ① 与仓库根 `README.md` 的「快速开始」。

## ① 入口

| 文档 | 内容 |
|---|---|
| [`../README.md`](../README.md) | 项目全貌、核心结果、架构图、快速开始、边界 |
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | 分层架构、一次判定的时序、扩展点 |
| [`FAQ.md`](FAQ.md) | 常见问题（没有板子能跑吗 / 为什么跨位置会崩 / 为什么没有数据集） |

## ② 数据与模型

| 文档 | 内容 |
|---|---|
| [`DATA_CARD.md`](DATA_CARD.md) | SW-CSI 数据卡：规模、协议、偏差、质量、隐私 |
| [`MODEL_CARD.md`](MODEL_CARD.md) | SeedNet 模型卡：结构、校准、指标、**失效模式速查** |
| [`../csi_firmware/DATA_DICTIONARY.md`](../csi_firmware/DATA_DICTIONARY.md) | CSV 132 列、npz 缓存、类别/域编号、`chain.db` 表结构 |
| [`FUSED-MODEL.md`](FUSED-MODEL.md) | 融合蒸馏模型（fused9）的对照与取舍 |
| [`ACCURACY-UPGRADE.md`](ACCURACY-UPGRADE.md) | 精度提升尝试的记录（含未采纳项） |

## ③ 结果与复现

| 文档 | 内容 |
|---|---|
| [`RESULTS.md`](RESULTS.md) | **数字唯一登记处**：可引用数值 + 已撤回数值 + 红线 |
| [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) | 环境、数据准备、逐条复现命令 |

## ④ 部署与产品

| 文档 | 内容 |
|---|---|
| [`../deploy/raspi/README-pi5.md`](../deploy/raspi/README-pi5.md) | 树莓派 5 一键部署、systemd、看门狗、"能做什么/做不到什么" |
| [`../deploy/pc/README.md`](../deploy/pc/README.md) | PC 端串口采集 + 推理 + 每日报告 |
| [`../app/README-app.md`](../app/README-app.md) | PWA / Flutter App 入口 |
| [`../app/miniprogram/README-miniprogram.md`](../app/miniprogram/README-miniprogram.md) | 微信小程序 |
| [`APP-MQTT.md`](APP-MQTT.md) | App 与 MQTT 的对接契约 |
| [`SELF-LEARNING.md`](SELF-LEARNING.md) | 自学习闭环：采样 → 自动标注 → 漂移 → 重训 |
| [`用户手册-家属版.md`](用户手册-家属版.md) · [`用户手册-机构版.md`](用户手册-机构版.md) | 面向使用者的说明 |
| [`下午采集操作卡.md`](下午采集操作卡.md) | 现场采集流程与质量控制 |
| [`方案-生活看护-M0-M3.md`](方案-生活看护-M0-M3.md) | 生活看护功能的阶段方案 |

## ⑤ 其他

| 文档 | 内容 |
|---|---|
| [`ROADMAP.md`](ROADMAP.md) | 路线图与"不打算做" |
| [`ETHICS.md`](ETHICS.md) | 伦理、隐私与负责任使用 |
| [`../CONTRIBUTING.md`](../CONTRIBUTING.md) | 贡献指南与门禁 |
| [`../SECURITY.md`](../SECURITY.md) | 安全边界与漏洞报告 |
