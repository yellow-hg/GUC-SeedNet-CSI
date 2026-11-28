# Changelog

> 本文件记录开发过程。其中若出现 `论文终稿/`、`审计/`、`守望项目-实施记录/` 等路径，指的是开发期内部资料，**这些内容不随本仓库分发**。数字口径以 [`docs/RESULTS.md`](docs/RESULTS.md) 为准。

本项目自 2026-11-14 起按 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)
格式记录变更；版本号暂用日期标记（`YYYY.MM.DD`）。

## [Unreleased]

### Added (2026-11-19 · 融合蒸馏 fused9)
- `distill_fused.py`：三模型教师 → seednet 骨干 + 9 类线性头（KD, T=3, α=0.5，段分组 5 折）；
  四组对比：A 头 88.3% / 投票 72.7% / fused9 74.5% / 旧 ONNX 71.2%（段级）。
- `raw/fused9.onnx` + `fused9.pth`（ONNX↔pth act 2.5e-6 / embed 3.8e-7）；
  `docs/FUSED-MODEL.md`；`raw/fused_eval.json`（5 条泄漏断言全过）。
- 结论：按 Lead 规则"≥投票−1.0 点"算达标（+1.8），但低于 A 头 13.7 点，
  **暂不切换 Pi 默认推理**；`deploy/raspi/install_pi.sh` 已附带安装，service 保留回退注释。

### Added (2026-11-19 · 三模型 9 类集成)
- `ensemble3.py`：C 适配器 `_CBackboneModel` 真加载 `unified_model.pth`（strict=False，missing=0），A/B/C 三票；B 按参考嵌入域门控（P1/P2 弃权），逐类"可用模型"归一化评分；`--all` 分两批评测（P03 66 段 / 旧数据 8 类抽样 ×10 段）。
- 结果 `raw/ensemble3_eval.json`：P03 窗级 **89.0%**（65 段）；旧数据抽样 **54.7%**（8 类，724 窗）。
- `seed_core.Watchman`：两 npz + unified 均存在时自动走 Ensemble3，输出 9 类契约（final_activity/conf/abstain/agreement/votes/probs9/fall_state/presence/ratio）；`/api/state` 白名单扩到 15 字段（新增 votes/probs9）。
- SSOT E23；契约测试 10 passed。

### Added (2026-11-19 · 统一 5 类模型)
- `train_unified.py`：5 类（empty/walk/run/sit/fall）统一模型，位置基线比值归一化 + 解冻 layer2/3 + 辅助数据(0.3)+SupCon(0.1)；三组协议（LOPO / 域内 5 折 / 联合 P03）3 seeds。
- 结果 `raw/unified_results.json`：LOPO 15.9/35.4/68.4（均值 **39.9%**，+21.0 点）；域内 P1 91.9 / P2 92.4 / P03 97.4；联合 P03 93.7；最终模型 holdout 94.0%。
- 消融：`ratio_csibench` 与 `csibench` 输入逐像素一致（1.5e-8）→ 基线比值归一化被逐帧功率归一化抵消，**增益不来自归一化**；`ratio_only` 仅 5.7%。
- `raw/unified_model.pth` + `raw/unified_model.onnx`（ONNX 未替换生产候选链：9 类/5 类语义冲突，TODO）。
- `论文终稿/figures/fig11_unified.png` + `tab_unified.md`；SSOT E21/E22。

### Added (2026-11-19)
- **P03 现场头**：`raw/onsite_head_P03.npz`（embedding128 + 标准化线性头，
  GroupKFold(5) by segment，OOF **94.7%**；旧记录 88.7% 为不同口径）。
- `seed_core`：存在现场头时自动替换 9 类头（不动骨干）；`/health` 返回
  `head/head_acc`；新增三道 OOD 护栏（幅度偏移 / 嵌入距离 / 活跃子载波），
  触发即拒识不告警，`ood_reason` 写入输出与见证链；双模型路由同步抑制。
- **多域模型**：`train_multidomain.py`（共享骨干 + 位置条件头 + 通用头，LOPO 三折 × 3 seeds），
  结果 `raw/multidomain_results.json`（LOPO 均值 **18.9%**，低于 30% 参考线，如实记录为负结果）。
- `论文终稿/figures/fig10_lopo.png` + `tab_lopo.md`；`plot_lopo.py`。
- 结果证据：`raw/ood_guard_check.json`（三道护栏 + 双模型抑制全部通过）。

### TODO（未完成，禁止对外宣称）
- K=20 现场微调 71.0%：尚未进 SSOT、无落盘结果文件 → 补齐前不得写入论文/答辩稿。
- 3DO 跨天 E5=41.1% 的可复现化：固定 cuDNN 后为 39.5%，需多 seed 重测后更新 SSOT。
- 树莓派端延迟实测（当前只有 PC 中位 6.4~8.2 ms/窗）。
- 镜像校正（mirror correction）端到端实现与验证。

## [2.0.0] - 2026-11-15

### Added
- **工程门禁** `tools/run_all_checks.py`（10 项）：py_compile / ONNX 对拍 / 论文版式与图数 /
  SSOT 禁词全库扫描 / 泄漏断言 / 泄漏证据文件 / 论文引用双向完整 / pytest / REST 隐私 TestClient /
  git 洁净；支持 `--skip`（CI 跳过 GPU 项）与 `--allow-dirty`；失败汇总 + exit 1。
- **开源仓库基座**：根 `README.md`（定位/90 秒快速开始/目录导航/带 E 编号的结果表/边界声明）、
  `LICENSE`（MIT 代码 + CC BY 4.0 数据，两段说明）、`CITATION.cff`、`CONTRIBUTING.md`、
  `docs/MODEL_CARD.md`、`docs/DATA_CARD.md`、`docs/REPRODUCIBILITY.md`、
  `.github/workflows/ci.yml`（Windows + ubuntu，允许跳过 GPU 项）、`Makefile`（check/papers/package）、
  `VERSION`=2.0.0、`requirements-dev.txt`。
- `tools/make_package.py`：文档+代码交付包（自动排除数据/人脸/权重/密钥）。
- `tests/test_api_contract.py`：10 条 REST 隐私契约测试（TestClient，无板子/无模型）。
- 3DO 跨天改 **3 seeds（0/17/42）** 确定性重跑：**38.6% ± 1.3**；旧单次 41.1% 标 `superseded`
  保留在 `C_cross_day.history`；SSOT 新增 **E17（跨域适配对照）/ E18（跨天多 seed）**。
- `csi_firmware/tools/config.py`：集中配置（路径/串口/形状/阈值/类别/模型候选），
  5 个模块改为 `import config`；核心脚本支持 `WATCHMAN_ROOT` 环境变量（CI 可移植）。

### Changed
- `watchman_seed/seed_api.py`：`/predict` 与 `/api/state` 改白名单响应（`PredictOut`/`StateOut`），
  `embedding`/`probs`/`coherence` 不再出响应体；`?debug=1` 仅本机；模型/链/库改惰性单例。
- `watchman_seed/seed_core.py`：`DATA_DIR` 支持 `WATCHMAN_DATA_DIR`；常量走 `config`。
- 论文 P3-EN 补引 [7][8][9]、P4-EN 补引 [11]–[14]；10 篇论文做到 `cited−listed=∅` 且
  `listed−cited=∅`（引用解析支持 `[12-14]` 区间）。
- `clean_protocol.py`：固定 cuDNN（deterministic）→ 同种子逐位可复现；JSON 记录
  `deterministic: true` 与确定性说明。

### Fixed
- ONNX 对拍门禁改为**数值校验**（act/embed 最大绝对差 ≤ 容差、argmax 一致、外部权重必需），
  不再依赖 JSON 里的字符串标记。
- 禁词扫描排除"禁词清单/审计/勘误/归档/门禁脚本自身"等元文件，避免误报。

### Security
- 隐私审计（`privacy_audit.py`）新增：字段信息量/身份与姿态可反推性/上云判定、
  采集面实测扫描、红线自检、REST 白名单契约、论文隐私表一致性校验。
- 论文隐私表修正两处与实测不符的表述（CSI 是否进交付包、摄像头是否采集过）。



### Added

- `tools/run_all_checks.py`：一条命令跑 7 项自检（py_compile / ONNX 对拍 / 论文版式 /
  SSOT 禁词 / 泄漏断言 / 隐私审计 / 引用自洽），全绿 exit 0，任一项失败 exit 1；
  报告写入 `审计/run_all_checks_report.json`。
- `tests/test_api_contract.py`：10 条 REST 隐私契约测试（pytest + FastAPI TestClient，
  不需要真板子/真实模型）；`requirements-dev.txt` 记录测试依赖。
- `csi_firmware/tools/config.py`：集中配置（根路径、COM 口、WIN/DECIM/类别表、
  0.88/9.15/0.15 等阈值、模型候选链）；`unified_dataset.py`、`seed_core.py`、
  `serial_live.py`、`mqtt_bridge.py`、`pi_infer.py` 改为 `import config`。
- `csi_firmware/tools/privacy_audit.py`：输出面/采集面/可反推性审计，写
  `raw/privacy_audit.json` 并校验 `论文终稿/figures/tab_privacy_matrix.md`；
  含红线自检（禁用绝对结论）与 REST 白名单契约检查。
- `csi_firmware/tools/clean_protocol.py`：新增 26 条泄漏硬断言
  （训练/测试索引互斥、按段分组无跨折、跨天协议训练域/测试域无交集），
  结果写入 `raw/clean_protocol_results.json` 的 `meta.leakage_checks`；
  另加"注入泄漏切分必须抛错"的 `meta.audit_selfcheck`。
- `make.cmd`：`make check`（run_all_checks + pytest）/ `make papers`（重排 10 篇 docx）/
  `make package`（纯文档+代码交付包，绝不含数据/人脸/权重）。
- `CHANGELOG.md`（本文件）。

### Changed

- `watchman_seed/seed_api.py`：
  - `POST /predict` 改白名单响应（`PUBLIC_FIELDS` 13 字段）+ Pydantic `PredictOut`，
    `embedding`/`probs`/`coherence` 不再出现在响应体；
  - `GET /api/state` 同样走白名单（`StateOut`）；
  - `?debug=1` 且仅本机回环才附带内部字段；
  - 模型/链/向量库改为惰性单例（import 不再加载模型，便于测试与受限启动）。
- `watchman_seed/static/index.html`：本机看板改请求 `/api/state?debug=1`，保留
  9 类概率分布与环境相干面板。
- `watchman_seed/seed_core.py`：`DATA_DIR` 支持 `WATCHMAN_DATA_DIR` 覆盖（测试用）；
  常量改由 `config.py` 提供。
- 10 篇论文 docx：按 IEEE 双栏 / 中文期刊单栏重排（内容零改动，逐篇比对差异 0）；
  随后插入真实数据图表（figures 1–6）。
- `论文终稿/figures/tab_privacy_matrix.md`：改为可被 `privacy_audit.py --check` 校验的
  输出面/采集面/可反推性三表；修正"CSI 不进交付包"与"摄像头从不采集"两处与实测不符的表述。
- 代码注释与 README：修正 3 处误引——ESP-Fi HAR 官方协议不是 LOSO（LOSO 为本项目自建）、
  CSI-Bench 官方为 7 个任务（非 9 类，且 231k 样本数未核实）、树莓派延迟无实测（不作承诺）。

### Fixed

- 评估协议数据泄漏（历史）：`run_super2.py` / `train_cnn.py` / `train_seednet.py`
  把 P2/3DO/WiFall 全量放进训练集却按完整域评估；已由 `clean_protocol.py` 的互斥协议
  替代，并以 26 条断言固化，防止以后改回去。
- `serial_live.py` 窗口口径（200 原始帧 = 1 s @200 Hz）→ 400 帧 → 2× 块平均 →
  200 帧 @100 Hz（2 s）。
- `seed_core.py`：空场基线统一读 `raw/amp_baseline.json`（实测 9.15，不再写死 9.25）；
  拒识时 `final_activity="不确定"`；双模型跌倒确认要求 `conf ≥ 0.5`。
- `pi_infer.py`：按固件真实格式 `CSI,<rssi>,<len>,<hex>` 解析，补 200→100 Hz 降采样，
  ONNX 路径按 `SEED_ONNX → tools/raw → 本地` 查找并校验 `.onnx.data`。
- `parity_onnx.py`：输出名对齐 `act_prob/embed`，去掉二次 softmax，结果写
  `raw/onnx_parity.json`，FAIL 时 exit 1。

### Removed

- 隐私资产从 `csi_firmware/tools/raw/` 整体迁出：198 张现场 JPG + 198 个配对
  npz/npy → `private/face_pairs/`（`.pth` 与 `.png` 保留原位，避免产品栈崩溃）；
  `raw/README_PRIVATE.md` 记录去向与红线。
- 论文 docx 中不再保留 markdown 分隔线 `---` 与 `**` 字面标记（转为真加粗）。

### Security

- REST 边界默认不再输出 128 维嵌入、逐类概率、相干分；调试通道仅本机。
- 隐私审计口径固定为"**本文未做重识别攻击实验，故不作安全性结论**"，禁止绝对化表述；
  `privacy_audit.py --check` 会扫描禁用词并校验交付包/论文中不含人脸图像。

---

## [2026.11.15]

### Added
- 泄漏自检（26 条断言 + 注入自测）、REST 白名单与契约测试、集中配置、全量自检脚本、
  隐私审计脚本、CHANGELOG、make.cmd。

### Changed
- 论文终稿 10 篇 journal 版式；论文引用自洽（cited − listed = ∅）；README/代码注释勘误。

### Fixed
- 3 处外部对标误引（ESP-Fi≠LOSO、CSI-Bench 7 任务、树莓派 50 ms 无实测）。
- 采集协议与训练脚本之间的"静默不互斥"（用可执行断言替代口头声明）。

## [2026.11.14]

### Added
- 三份独立审计：`审计/01-代码与可复现性.md`、`02-文档与交付.md`、`03-数据与合规.md`，
  以及 `审计/00-审计总报告.md`。
- 论文终稿 10 篇（EN 5 + ZH 5）：md 与 docx 初版。
- 图表资产 `论文终稿/figures/`（架构图、符号翻转、跨域失效、逐类 F1、协议示意）。

### Changed
- 按 `指标口径登记表-SSOT.md` 全库勘误：删除 state-of-the-art / eight-month 等越界表述，
  撤回 78.x、94.x、67–69 等旧协议数字，3DO 改为 41.1%（互斥）/56.9%（独立复现）。
- 现场采集目录、看板字段、模型候选链统一到实际可运行状态。

### Fixed
- `seed_api.py` 读取 `live_state.json` 的句柄泄漏（WinError 5）；
- 串口实时链的 UTF-8 输出、单实例锁与日志节流。
