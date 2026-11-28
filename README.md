<div align="center">
  <img src=".github/assets/banner.svg" alt="GUC · SeedNet CSI" width="100%" />
</div>

<h2 align="center">GUC · SeedNet CSI</h2>

<p align="center">
  <b>两块 ESP32-S3（约 ¥100）· 无摄像头 · Wi-Fi CSI 人体动作与跌倒感知</b><br/>
  <sub>从固件、数据集、模型、评测协议，到树莓派部署与"它在哪里失效"的完整证据链</sub>
</p>

<p align="center">
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-MIT%20%2B%20CC%20BY%204.0-2ea44f.svg"></a>
  <img alt="Python" src="https://img.shields.io/badge/python-3.10%20%7C%203.12-3776ab.svg">
  <img alt="Platform" src="https://img.shields.io/badge/platform-ESP32--S3-e7352c.svg">
  <img alt="Inference" src="https://img.shields.io/badge/inference-ONNX%20Runtime%20%7C%20PyTorch-005CED.svg">
  <img alt="Tests" src="https://img.shields.io/badge/pytest-74%20passed-success.svg">
  <img alt="Docs" src="https://img.shields.io/badge/docs-%E6%95%B0%E6%8D%AE%E5%8D%A1%20%C2%B7%20%E6%A8%A1%E5%9E%8B%E5%8D%A1%20%C2%B7%20%E5%A4%8D%E7%8E%B0%E6%8C%87%E5%8D%97-8b5cf6.svg">
  <img alt="Status" src="https://img.shields.io/badge/status-research%20prototype-orange.svg">
  <a href="https://github.com/yellow-hg/GUC-SeedNet-CSI/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/yellow-hg/GUC-SeedNet-CSI/actions/workflows/ci.yml/badge.svg"></a>
</p>

<p align="center">
  <a href="#这是什么">这是什么</a> ·
  <a href="#核心结果">核心结果</a> ·
  <a href="#系统架构">系统架构</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="#仓库地图">仓库地图</a> ·
  <a href="#诚实的边界">边界</a> ·
  <a href="#引用">引用</a>
</p>

> **English (TL;DR)** — Watchman / SeedNet is a reproducible Wi-Fi CSI sensing stack for single-room
> activity and fall monitoring on two ESP32-S3 boards (~¥100). It ships the ESP-IDF firmware, the
> capture→train→evaluate→deploy pipeline, ONNX models, a REST/MCP service, a PWA/mini-program client,
> and — most importantly — a segment-disjoint evaluation protocol together with quantified **negative**
> results: zero-shot cross-position accuracy (7.30% / 21.13%) falls *below* the majority-class baseline,
> because the antenna-height-dependent body effect flips sign. Every number is registered with its
> protocol and its allowed interpretation in [`docs/RESULTS.md`](docs/RESULTS.md); everything else in this
> repo is engineering around that fact.

---

## 这是什么

一套**从射频到告警**的开源实现：两块 ESP32-S3 建立 2.4 GHz 链路，接收端读取信道状态信息（CSI）幅度，
经 200 Hz → 100 Hz 块平均、2 秒窗口归一化后，由轻量卷积网络（SeedNet / CSICNN）输出
「是否有人 + 9 类动作 + 跌倒判定 + 拒识」，再经 REST / MCP / PWA / 树莓派服务对外提供。

它**不是**又一个"刷高准确率"的 CSI 仓库。它交付四样东西：

| # | 交付物 | 位置 |
|---|---|---|
| 1 | 可复现的**双板采集 → 训练 → 评测 → 部署**管线 | `csi_firmware/`、`tools/`、`deploy/` |
| 2 | 按**录制段分组**的互斥评估协议（同一段录音的窗口不跨折） | `csi_firmware/tools/clean_protocol.py` |
| 3 | 一组**低于多数类基线**的跨域负结果 + 物理解释 | 本文 [核心结果](#核心结果)、`docs/RESULTS.md` |
| 4 | 一条能跑通的全量自检门禁（10 项） | `python tools/run_all_checks.py` |

**三个可验证的卖点**

- 💰 **成本**：双板套件约 ¥100（E14，仅指双板，不含主机/安装/运维）。
- 📏 **口径**：所有精度都是**段级互斥**结果，同一段录音的全部窗口被锁在同一折；README、文档与结果台账共用同一套登记数字。
- 🧪 **负结果**：跨位置零样本 7.30% / 21.13%（多数类基线 22.43% / 22.24%）——**低于基线**，并给出机理与可复现证据。

---

## 核心结果

> 结果台账：[`docs/RESULTS.md`](docs/RESULTS.md)。下表每个数字都带证据编号，未登记的数值一律不得对外引用；
> 历史值与撤回项同样记录在台账里。

| 设置 | 结果 | 编号 | 协议 |
|---|---|---|---|
| 域内 8 类 · P1（板高 75 cm） | **72.94% ± 2.16** | E1 | 5 折，按 CSV 段分组，seed=0 |
| 域内 8 类 · P2（板高 40 cm） | **69.68% ± 1.97** | E2 | 同上 |
| 跨位置 P1→P2（零样本） | **7.30%** | E3 | 源位置全段训练 → 目标位置全段测试 |
| 跨位置 P2→P1（零样本） | **21.13%** | E4 | 同上 |
| 目标位置适配（每类 20 段全量微调） | **70.99% ± 0.48**；balanced 61.87%，macro-F1 0.594，fall-F1 0.968 | E17 | P1 从头训练基座 → P2 适配，3 seeds |
| 跨人 LOSO（CNN） | 32.92% ± 3.28 | E7 | ESP-Fi HAR 本地缓存，8 折留一受试者 |
| 跌倒 F1（手工特征 RF，非本模型） | 0.94 | E10 | 26 维手工特征 + 随机森林，P1 域内 |
| 跨天 3DO | **撤回** | E18 | 原始缓存把官方 b（空场）当运动、漏 w（行走），语义错误 |
| 双板硬件预算 | ≈ ¥100 | E14 | 双板采购价，不含主机/安装/运维 |

**一句话读法**：同位置可用（≈70%），换位置就崩（< 多数类基线），
但**每类 20 段目标域标注**能把 7~21% 拉回 70.99%。所以本项目的立场是
「警示 + 每房间现场校准」，而不是「开箱跨域通用」。

<details>
<summary>为什么跨位置会崩？（机理摘要）</summary>

| 位置 | 空场幅度 | 有人时其他类均值 | 人体效应 |
|---|---|---|---|
| P1（75 cm，桌沿） | 9.347 | 5.928–7.562 | **遮挡主导 → 幅度下降（−36.6%）** |
| P2（40 cm，床沿） | 5.547 | 6.821–7.958 | **反射主导 → 幅度上升（+22.9%）** |

同一批人、只改天线高度，幅度作用方向就翻转（E15）。模型学到的是该位置的几何，
不是普适的人体表征——这是**物理机理层面的失效**，不是调参问题。完整推导与实验见
[`docs/RESULTS.md`](docs/RESULTS.md) 与 [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md)。
</details>

---

## 系统架构

```mermaid
flowchart LR
  subgraph A["① 采集层"]
    TX["TX 板 · STA<br/>200 Hz 单播 64B"] -->|2.4 GHz CH6| RX["RX 板 · SoftAP<br/>CSI 回调"]
    RX -->|UART 921600<br/>CSI,rssi,len,hex| SER["电脑 / Pi 串口"]
  end

  subgraph B["② 预处理层"]
    SER --> CAP["capture_panel<br/>分段 · 质量 · 人工标签"]
    CAP --> IO["csi_io<br/>I/Q → 幅度 [T,64]"]
    IO --> DEC["2× 块平均<br/>200 → 100 Hz"]
    DEC --> WIN["200 帧窗（2 s）<br/>逐时刻功率归一化"]
  end

  subgraph C["③ 模型层"]
    WIN --> SEED["SeedNet / CSICNN<br/>9 类 + presence + 嵌入"]
    SEED --> CAL["温度校准 · 拒识阈值<br/>质心漂移 · 现场线性头"]
  end

  subgraph D["④ 服务层"]
    CAL --> API["seed_api · REST :8321"]
    CAL --> MCP["seed_mcp · MCP 工具"]
    API --> APP["PWA / Flutter / 小程序"]
    API --> CHAIN["见证链（哈希链）<br/>向量库 kNN"]
    MCP --> AGENT["AI 宿主 / Agent"]
  end

  subgraph E["⑤ 部署层"]
    API --> PI["树莓派 5 · systemd<br/>watchman-api/serial/app/watchdog"]
    PI --> ALERT["MQTT / 通知 / 看板"]
  end
```

分层职责、一次判定的时序与数据流见 [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)。

---

## 快速开始

### 0 · 环境

```bash
git clone https://github.com/yellow-hg/GUC-SeedNet-CSI.git
cd GUC-SeedNet-CSI
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install numpy onnxruntime                        # 最小可跑集
```

> 训练/复现需要 PyTorch（`pip install -r requirements-train.txt`）；
> 固件编译需要 ESP-IDF v5.5.6。核心代码**不依赖** GPU 即可跑通推理与自测。

### 1 · 无板子、无数据：跑通推理链（约 30 秒）

```bash
python watchman_seed/pi_infer.py --source demo
```

预期：每秒打印一行 `presence=True 动作=… (置信度) 比值=…`。
模型默认从 `csi_firmware/tools/raw/seednet_final.onnx` 加载（已随仓库提供，含外部权重 `.onnx.data`）。

### 2 · 端到端自测（6 项，需要 PyTorch）

```bash
pip install -r requirements-dev.txt
python watchman_seed/selftest.py
```

预期：`全部 6 项 PASS`——模型加载、存在闸门、向量库 kNN、漂移检测、见证链防篡改、三层路由。

### 3 · 契约测试与工程门禁

```bash
python -m pytest tests/ -q                       # 74 passed
python tools/run_all_checks.py --allow-dirty     # 10 项门禁（数据/GPU 项需先备数据）
```

### 4 · 起服务（REST + PWA）

```bash
cd watchman_seed
python -m uvicorn seed_api:app --host 127.0.0.1 --port 8321
# 交互文档 http://127.0.0.1:8321/docs ；前端 app/ 另起静态服务器（默认 :8080）
```

### 5 · 真机链路（2× ESP32-S3）

```bash
# a) 编译烧录：RX → 接电脑那块（SoftAP + CSI），TX → 另一块（STA 200 Hz 单播）
cd csi_firmware/csi_rx && idf.py set-target esp32s3 && idf.py build flash monitor
cd csi_firmware/csi_tx && idf.py set-target esp32s3 && idf.py build flash monitor

# b) 采集（可视化面板，含质量判定与人工标签复核）
python csi_firmware/tools/capture_panel.py --output-root csi_firmware/tools/raw/capture

# c) 实时推理
python watchman_seed/pi_infer.py --source serial --port COM12 --baud 921600
```

硬件接线、串口踩坑（target 选错 / CSI 未开 / CSI 配置必须在 `esp_wifi_start()` 之后）见
[`csi_firmware/README.md`](csi_firmware/README.md)。

---

## 仓库地图

| 路径 | 职责 |
|---|---|
| `csi_firmware/` | **采集与实验层**：`csi_rx/`（ESP-IDF SoftAP + CSI）、`csi_tx/`（STA 200 Hz 发包）、`tools/`（采集/预处理/训练/评测/导出，154 个脚本） |
| `watchman_seed/` | **产品栈**：`seed_core`（推理 + 见证链 + 向量库）、`seed_api`（REST）、`seed_mcp`（MCP）、`pi_infer`（ONNX 边缘推理）、`alert_manager`、`mqtt_bridge` |
| `watchman_life/` | 生活看护模块：基线、异常、门控、回放、报告、房间隔离 |
| `omni_csi/` | **研究线**：异构标签空间统一模型（共享编码器 + 10 类本体 + 有界 TTA + 保形阈值） |
| `app/` | 客户端：PWA（`index.html` / `life/` / `settings.html`）、Flutter App（`watchman_app/`）、微信小程序（`miniprogram/`） |
| `deploy/` | 部署：`pc/`（串口采集 + 每日报告）、`raspi/`（Pi 5 一键安装 + systemd + 看门狗） |
| `learning/` | 自学习闭环：采样、自动标注、漂移监控、模型注册、夜间重训 |
| `tests/` | REST 隐私契约测试（pytest，74 项） |
| `tools/` | 工程门禁（`run_all_checks.py`）与运维小工具 |
| `results/` | 评测证据 JSON（每个结论都能追到文件） |
| `docs/` | 数据卡、模型卡、架构、复现指南、结果台账、路线图、FAQ、伦理说明 |
| `handbook_figs/` | 原理示意图（采集链路、信号处理、双高度效应） |

---

## 数据

**SW-CSI**（本项目自采，发布名 *Watchman-SW-CSI*）

| 项 | 值 |
|---|---|
| 规模 | 540 段（P1 270 + P2 270），8 类，6 名受试者，约 10 s/段 |
| 位置 | P1 = 板高 75 cm（遮挡主导）· P2 = 板高 40 cm（反射主导） |
| 采样 | 实测 199.36–245.05 Hz（逐段均值 206.60 Hz）；训练统一 100 Hz（2× 块平均） |
| 子载波 | 标称 64 / 有效 52（恒零索引 0–5、32、59–63） |
| 类别 | empty / walk / run / turn / jump / wave / squat / fall |
| 文件 | `p{1,2}_{class}_{index:03d}.csv`，132 列 = 4 元数据 + 64×I/Q |

字段字典见 [`csi_firmware/DATA_DICTIONARY.md`](csi_firmware/DATA_DICTIONARY.md)，偏差与伦理见
[`docs/DATA_CARD.md`](docs/DATA_CARD.md)。

> ⚠️ **自采人体数据不随仓库分发**：书面知情同意已取得，机构伦理审查仍在进行。
> 仓库只含代码、协议与指标登记表；人脸/摄像头资产隔离在本地 `private/`，从未入库。
> 公开数据集（3DO / ESP-Fi HAR / LOS-NLOS / WiFall / CSI-Bench）亦不入库，受各自许可约束。

---

## 模型

| 模型 | 规模 | 输入 | 输出 | 用途 |
|---|---|---|---|---|
| **SeedNet** | ≈259k 参数 | `[1,1,64,200]` | 9 类动作 + presence + 128 维嵌入 + 域/重建头 | 主模型，ONNX 边缘推理 |
| **CSICNN**（论文口径） | 198,926 参数 | `[64,200]` | 8 类 | 论文中互斥协议的主分类器 |
| **Ensemble3** | A/B/C 三模型 | 同上 | votes + probs9 + abstain | 产品栈，域门控 |
| **fused9** | 单模型蒸馏 | 同上 | 9 类 | 离线对照（未切换为默认） |
| **OmniCSI** | 共享编码器 + 本体头 | 4 通道 | 10 类本体 + 数据集 active set | 异构标签空间研究线 |

模型卡（结构、校准、失效模式速查）见 [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md)；
随仓库提供的权重：`csi_firmware/tools/raw/{seednet_final,fused9,unified_model}.{pth,onnx,onnx.data}`。

---

## 评测协议（为什么这些数字可信）

1. **段级互斥**：同一段录音切出的所有窗口只属于一个折，绝不跨折——这是 CSI 领域最常见的泄漏点。
2. **一次性留出**：目标位置的整段整类留出做零样本测试，不参与任何训练/调参。
3. **基线必须并列**：每个跨域数字旁边都写多数类基线（22.43% / 22.24%），低于基线就是"不可用"，不粉饰。
4. **泄漏断言**：`clean_protocol.py` 内置 26 条断言（段重叠、时间戳重叠、类别泄漏等），结果文件必须记录 `all_assertions_passed=true`。
5. **单源登记**：任何对外数字都必须能在 [`docs/RESULTS.md`](docs/RESULTS.md) 找到编号，并附"允许解释"与"禁止推论"。

复现步骤见 [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md)。

---

## 部署形态

| 形态 | 入口 | 说明 |
|---|---|---|
| PC | `deploy/pc/run_all.py` | 串口采集 + 推理 + 每日报告 |
| 树莓派 5 | `sudo bash deploy/raspi/install_pi5.sh` | 4 个 systemd 服务（api/serial/app/watchdog），无 torch 时自动降级纯 ONNX |
| PWA | `app/index.html` | 手机浏览器即用，支持离线缓存与推送 |
| Flutter App | `app/watchman_app/` | Android 原生外壳 |
| 微信小程序 | `app/miniprogram/` | 家庭端轻量看板 |
| MCP | `watchman_seed/seed_mcp.py` | 注册进 AI 宿主，提供 `sense_window` / `search_similar` / `verify_chain` 等工具 |

Pi 部署细节与"Pi 能做什么、做不到什么"见 [`deploy/raspi/README-pi5.md`](deploy/raspi/README-pi5.md)。

---

## 诚实的边界

1. **跨域基本不可用**：零样本换位置 7.30% / 21.13%，**低于多数类基线**；这是天线几何导致的物理失效，不是调参问题。
2. **跨人同样损失严重**：LOSO 32.92%，远低于同位置 ≈70%。
3. **数据规模小**：540 段 / 6 人 / 单房间 / 两个高度，且无逐段受试者标签（因此自采数据做不了 LOSO）。
4. **校准是前提，不是可选项**：换房间必须先采空场基线 + 每类少量现场样本；未校准时拒识层大量输出"不确定"是**正确行为**。
5. **不做身份识别**：模型只输出动作类别；嵌入是否可被重识别**未做攻击实验**，不作安全结论。
6. **不承诺实时性**：PC 上 ONNX 中位约 6.4–8.2 ms/窗；树莓派未实测，不作延迟承诺。
7. **不是医疗器械**：不得作为独居老人的唯一监护手段。
8. **历史数字已作废**：`78.2 / 78.4 / 78.6 / 94.3 / 94.9 / 41.1 / 38.6` 等一律不得引用，见 [`docs/RESULTS.md`](docs/RESULTS.md) 的撤回清单。

---

## 研究产出

本项目围绕「校准驱动的部署管线」与「跨域失效机理」形成了 5 个研究切面（系统 / 机理 / 数据集 / 综述 / 理论短文），
中英文各一版。**论文原文不随本仓库分发**，需要时请联系项目组；本仓库只提供代码、模型、评测协议与复现证据。

---

## 路线图

- [x] 双板固件 + 540 段自采数据 + 互斥评测协议
- [x] REST / MCP / PWA / Pi 5 部署 + 见证链
- [x] 工程门禁（8 项）+ 74 项契约测试 + CI
- [ ] 机构伦理审查闭环 → 数据集公开发布（CC BY 4.0）
- [ ] 干净的从头预训练 + 独立测试集（去除旧骨干的目标域暴露）
- [ ] 相位/多普勒域特征（当前仅幅度）
- [ ] 长期误报率与真实家庭部署测量
- [ ] 事件级告警指标（当前只有窗级）

详见 [`docs/ROADMAP.md`](docs/ROADMAP.md)。

---

## 引用

```bibtex
@software{guc_seednet_csi_2026,
  title   = {GUC SeedNet CSI: A Reproducible Wi-Fi CSI Sensing Stack on ESP32-S3},
  author  = {{Watchman Project Team, Geely University of China}},
  year    = {2026},
  version = {2.0.0},
  note    = {Code: MIT; Docs: CC BY 4.0; Dataset: release pending ethics review},
  url     = {https://github.com/yellow-hg/GUC-SeedNet-CSI}
}
```

机器可读版本：[`CITATION.cff`](CITATION.cff)。

## 许可

- **代码**：[MIT](LICENSE)
- **文档、论文与图表**：[CC BY 4.0](LICENSE-DATA.md)
- **数据**：自采人体数据**尚未发布**（[数据特别声明](LICENSE-DATA.md#2-自采数据尚未发布)）；第三方数据集遵循各自许可

## 贡献

欢迎 issue / PR。请先读 [`CONTRIBUTING.md`](CONTRIBUTING.md)：提交前跑
`python tools/run_all_checks.py` 与 `python -m pytest tests/ -q`，并**不要**在文档里引入未经 SSOT 登记的数字。

## 团队与致谢

吉利学院 · 智能科技学院 · 守望项目组（本科生团队 + 指导教师）。
感谢 ESP-IDF、ONNX Runtime、FastAPI、Flutter 等开源项目。

---

<div align="center">
  <sub>如果这个仓库里"失败的部分"对你比"成功的部分"更有用，那它就算写对了。</sub>
</div>
