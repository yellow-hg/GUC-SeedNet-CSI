# OmniCSI · Data Card

> 版本：2026-11-23｜仅描述本仓库使用的数据与预处理；原始数据许可以各数据集官方记录为准。

## 1. 数据源

| 数据集 | 来源 | 规模 | 类别 | 许可/备注 |
|---|---|---|---|---|
| SW-CSI（自采） | 2×ESP32-S3，2.4 GHz CH6，~200 fps | 540 段 / 4,888 窗，P1+P2 双高度 | 8 类 | 自采；知情同意/伦理以项目台账为准 |
| P03（自采目标房间） | 同上 | 65 段 / 577 窗 | 4 类（empty/walk/run/sit），无跌倒 | 只做测试，不参与训练 |
| ESP-Fi HAR | Wen et al., Ad Hoc Networks 186:104192, 2026 | 2,240 样本 / 17,920 窗 | 7 类 | CC BY 4.0；官方仓库 |
| LOS/NLOS | Alsaify et al., Data in Brief 33:106534, 2020 | 401 窗 | 6 类 | 学术使用；Intel 5300 |
| 3DO | Strohmayer et al., Springer 2024；Zenodo 10925351 | 51 段 / 612 窗（子采样） | 4 类 | 以 Zenodo 记录为准；穿墙、单人、3 天 |

## 2. 预处理

- 幅度：自采 200 Hz → 隔帧抽样 100 Hz；ESP-Fi 100 Hz；LOS 320→100 Hz；3DO 100 Hz。
- 子载波：统一补零到 64；有效子载波数 64/52/30/52；用 mask 通道标记。
- 窗口：200 帧（2 s），自采/ESP-Fi stride 100；LOS 每 trial 1 窗；3DO 每录制最多 12 窗。
- 输入通道：功率占比、子载波时间 z-score、时间差分、有效子载波 mask。
- 归一化：逐时刻跨子载波功率和 = 1；不做全局 z-score（保留相对结构）。

## 3. 切分与防泄漏

- 单元 = 录制段/trial/sample；同一段的窗口只进 train 或 test。
- 域内：按段分层 70/15/15。
- LODO：留一数据集；源集 85/15 train/val；目标集全部测试。
- common4：`walk/turn/squat/fall`；3DO 不参与（无 turn/squat/fall）。
- P03：只做目标测试，不参与训练。

## 4. 标签映射

- ESP-Fi 动作号：1 run, 2 walk, 3 jump, 4 squat, 5 arm_wave, 6 turn, 7 fall（以 `.mat` 文件夹核对；README 映射有误）。
- 3DO：background→empty, walk→walk, sit→sit, lie→lie。
- LOS/NLOS：sit/fall/lie/walk/turn/squat。
- 自采：empty/walk/run/turn/jump/wave/squat/fall；P03 的 stand 合并到 sit。

## 5. 隐私与伦理

- 不含摄像头/人脸；但 CSI 可推断存在/动作，属于敏感数据。
- 自采数据涉及人体受试者；公开前须完成伦理审批与知情同意核验。
- 不得用于未经同意的持续监护、身份识别或商业监控。
- 数据集许可：ESP-Fi CC BY 4.0；LOS/NLOS 与 3DO 以官方记录为准；自采数据未公开。

## 6. 已知偏差

- 自采受试者/会话有限；P03 仅单人单会话。
- 3DO 单人、无跌倒；LOS/NLOS 测试段少（60 段）。
- ESP-Fi 受试者 8 人、4 环境；不能代表全部人群/户型。
- 动作执行方式跨数据集不完全一致（同名类≠同分布）。
