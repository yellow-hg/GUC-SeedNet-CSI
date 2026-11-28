# 守望 WiFi-CSI 数据集 · 数据字典

- 适用项目：`<repo>`（WiFi CSI 人体感知 / 养老跌倒检测）
- 版本：2026-11-14 · 与当前工作区代码逐行核对
- 核实方式：每条结论要么给出 `文件:行号`，要么给出可复现的实测命令与结果；**凡代码里找不到依据的，一律标"代码未定义/未核到"，不做推测性补全**。
- 规模基准：自采 CSV 540 个文件 / 1,118,034 帧（`raw\p{1,2}_*.csv` 逐文件行数实测）；
  统一训练集按代码窗口公式核算 **19,452** 个窗口（ours 2687 + 3DO 7466 + ESP-Fi 8960 + LOS/NLOS 339）。

---

## 1. 资产总览

| 资产 | 位置 | 规模（实测） | 说明 |
|---|---|---|---|
| 自采 CSI（无人脸） | `csi_firmware\tools\raw\p*_*.csv` | 540 文件 / 1,118,034 帧 | 格式见 §2 |
| 自采人脸+CSI 配对 | `private\face_pairs\{auto,instruct,labeled,campairs}` | 198 jpg + 179 npz + 19 npy | **隐私数据，已从 `tools\raw` 剥离**，见 `tools\raw\README_PRIVATE.md`；不参与本字典的公开数据部分 |
| 模型权重 | `csi_firmware\tools\raw\*.pth` | 49 个 | 产品栈硬依赖，勿移动（`watchman_seed\seed_core.py:17-24`） |
| 公开数据集缓存 | `refs\*.npz` | 4 个（约 279 MB） | 见 §3 |
| 见证链 | `watchman_seed\data\chain.db` | 3247 行（2026-11-14 21:15，仍在增长） | 见 §7 |
| 嵌入向量库 | `watchman_seed\data\vectors.npz` | **当前不存在** | 结构见 §8，首次 `VectorStore.add()` 时创建 |

---

## 2. 自采 CSV 格式（132 列）

### 2.1 列定义

每个 CSV **无表头**（`csi_io.py:87-88` 强制 `header=None`），每行一帧，**132 列**：

| 列索引 | 字段 | 类型/单位 | 含义 | 代码依据 |
|---|---|---|---|---|
| 0 | `frame_id` | int，从 0 起 | 段内帧序号 | `collect.py:168`；`collect_gui.py:556` |
| 1 | `timestamp` | float，秒 | 相对本段开始的时刻 | 同上 |
| 2 | `rssi` | int，dBm | 该帧 RSSI | 同上；`csi_io.py:93-94` 读第 1/2 列 |
| 3 | `n_sub` | int | 子载波数，**本数据集恒为 64** | `collect.py:101`（`N_SUB_FIXED = 64`）；`collect_gui.py:52`（`N_SUB = 64`） |
| 4 … 131 | `I0,Q0,I1,Q1,…,I63,Q63` | int（来自 int8 原始字节） | 64 个子载波的复数 CSI，**imag/real 交替**；共 128 列 = 2×64 | `collect.py:167-169`（`+ iq.tolist()`）；`collect.py:167` 注释"imag,real 交替"；`csi_io.py:11-15` |

- 列数恒等式：**132 = 4（元数据）+ 2×64（I/Q）**（`csi_io.py:11-15`；实测 `p1_walk_001.csv`/`p2_fall_001.csv`/`p1_empty_001.csv` 均为 132 列、`n_sub=64`、数据列 128）。
- 数据列写的是**十进制整数**（原始 int8 的数值）；`csi_io.load_csi_csv` 以 `float32` 读入。
- 幅度换算：`amp = sqrt(real² + imag²)`，相位 `phase = atan2(imag, real)`；
  即 **偶数列（4,6,8…）当 imag、奇数列（5,7,9…）当 real**（`csi_io.py:105-109`，`61-74`）。
- 读入时会 `dropna(axis=0, how="any")`（`csi_io.py:89`），含空值/残缺的行会被丢弃。

### 2.2 有效子载波：52 个有效 + 12 个恒零

- 固定 64 子载波，其中 **52 个有效、12 个恒零**；**恒零索引 = 0,1,2,3,4,5,32,59,60,61,62,63**（即 `0-5 / 32 / 59-63`）。
- 实测（40 个文件 × 前 5 行 = 200 行）：**197 行**严格等于该 12 个恒零索引；另 **3 行**在 27/28/29 上额外出现零（有效子载波降为 49~50）。
- 依据：采集端把不定长 CSI 包**定长补零到 64 子载波**（`collect.py:132-136`：`out = np.zeros(N_SUB_FIXED*2); out[:n] = arr[:n]`；`collect_gui.py:552-554` 同理）。
  因此**代码只保证"64 列定长"，没有标注哪些是空/保护/直流子载波**——12 个恒零位的物理含义（DC / guard / null）属于**代码未定义/未核到**；
  个别行多出的零最可能来自短包补零，但**代码未定义**该情形。
- 模型侧不剔除这 12 位：`pad_subcarriers()` 只补零/裁剪、不筛选（`unified_dataset.py:68-76`），故 64 维输入里恒有 12 个恒零位（占 18.75%）。

### 2.3 采样率

| 项 | 值 | 依据 |
|---|---|---|
| 代码名义采样率 | 200 Hz（原始），降采样 ÷2 → 100 Hz | `watchman_seed\pi_infer.py:33`（`FS_RAW = 200.0`，注释"实测 199~245 Hz"）；`unified_dataset.py:47-49`（注释：200→100 Hz）与 `:56`（`DS_OUR = 2`） |
| **实测**（由列 1 时间戳反推） | 均值 **215.5 Hz**，中位 216.9，范围 202.7 ~ 222.4 Hz（60 个文件抽检，每文件平均 2001 帧；全量 540 文件平均 2070.4 帧，见 §4.4） | 本次核实脚本 |
| 有效采样率 | 代码按"200 ÷ 2 = 100 Hz"处理；按实测应为 ≈107.7 Hz | 代码中**没有**重采样到 200 Hz 的步骤（`unified_dataset.py:79-86` 只是 `a[::ds]` 抽点） |

> 结论：`to_windows()` 的"2 秒窗"是**按 100 Hz 名义值**设计的；真实采样率偏高约 7.8%，即一个 200 帧窗口实际约 1.86 秒。**代码未定义**该偏差的校正方式。

### 2.4 文件命名

- 规则：`{session}_{label}_{idx:03d}.csv`，例 `p1_walk_001.csv`（`collect.py:256`、`collect_gui.py:349,530`）。
- `session` 实测只有 **`p1` / `p2`**（两个受试者/场次）；`label` 实测 8 类；`idx` 从 `001` 起。
  注意：代码默认值并不是 p1/p2——`collect.py:187` 默认 `room1`、`collect_gui.py:569` 默认 `p1`，实际 `p1/p2` 是采集时人工传入的 session。
- 实测量表（共 540）：

| session | empty | walk | run | turn | jump | wave | squat | fall | 小计 |
|---|---|---|---|---|---|---|---|---|---|
| p1 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 60 | 270 |
| p2 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 60 | 270 |

- `collect.py:288` 还会写 `<session>_<label>_report.csv` 采集报告；但 **`raw\` 下实测 0 个 `*_report.csv`** → 实际产出方式**未核到**（可能采集用的是 `collect_gui.py`，它不写 report）。

### 2.5 `csi_io.load_csi_csv` 契约（四元组）

```python
ts, rssi, amp, phase = load_csi_csv(path, want_phase=False)   # csi_io.py:77-116
```

| 返回值 | 形状/类型 | 含义 | 依据 |
|---|---|---|---|
| `ts` | `(T,)` float | 时间戳（秒） | `csi_io.py:93` |
| `rssi` | `(T,)` float | 每帧 RSSI（dBm） | `csi_io.py:94` |
| `amp` | `(T, N)` float32，本数据集 `N=64` | 幅度 | `csi_io.py:96,109` |
| `phase` | `(T, N)` 或 `None` | 相位；`want_phase=False`（默认）时返回 `None` | `csi_io.py:77,110` |

- 自动识别两种格式：`数据列数 == n_sub` → 旧幅度格式（`phase=None`，`csi_io.py:100-102`）；
  `数据列数 == 2×n_sub` → I/Q 格式（`csi_io.py:104-111`）；都不匹配则 `ValueError`（`csi_io.py:114-116`）。
- ⚠ **文档与实现不一致**：模块 docstring 写成 `ts, rssi, amp, phase, iq = load_csi_csv(path)`（`csi_io.py:19`）是 **5 个返回值**，
  但函数实际只返回 4 个元组。**以代码为准**（4 个）；第 5 个返回值**代码未定义**。

---

## 3. `refs\` 下 4 个 npz 缓存

均为 `np.savez_compressed` 产物，key 与形状如下（形状为**实测**，非文档抄写）：

| 文件（大小） | key | 形状 / dtype（实测） | 语义 | 生成/使用依据 |
|---|---|---|---|---|
| `3do_cache.npz`（49.3 MB） | `amp` | (3733, 400, 52) float32 | 3DO 幅度窗，**400 帧/样本** | `convert_3do.py:121`；窗口 `WIN=STRIDE=400`（`convert_3do.py:39-40`） |
| | `act` | (3733,) int64，取值 0/1/2 | 0=行走/运动，1=躺下(跌倒模拟)，2=坐着 | `convert_3do.py:33-37,86` |
| | `day` | (3733,) int64，取值 0/1/2 | d1/d2/d3 | `convert_3do.py:38,87`；`day_names` 实测 `['d1','d2','d3']` |
| | `pos` | (3733,) int64，实测全 0 | 位置标签（**未使用，语义代码未定义**） | `convert_3do.py:121` |
| | `act_names` / `day_names` | (3,) `<U8` / (3,) `<U2` | 中文类名/日名 | `convert_3do.py:122-123` |
| `espfi_cache.npz`（209.1 MB） | `X` | (2240, 950, 52) float32 | ESP-Fi HAR 幅度，950 帧/样本 | `build_espfi_cache.py:48,101` |
| | `meta` | (2240, 4) int16，列 = `[env, subj, act, trial]` | env 实测 1~4；subj 1~8；act 1~7；trial 1~10 | `build_espfi_cache.py:49,59` 注释列义 |
| `wifall_cache.npz`（16.0 MB） | `X` | (928, 200, 64) float16 | WiFall 幅度，已重采样到 200 帧/64 子载波 | `convert_wifall.py:158`；`convert_wifall2.py:132` |
| | `act` | (928,) int64 = **U2I 编码** | 实测 {1:118, 4:116, 7:464, 8:230} → walk/jump/fall/sit | `convert_wifall.py:154`；`run_super.py:46`（"已经是 U2I 编码"） |
| | `subj` | (928,) int16 | 受试者 0~9（10 人） | `convert_wifall.py:142,155` |
| | `split` | (928,) `<U10` | train / validation / test | `convert_wifall.py:158` |
| | `label` | (928,) `<U5` | 原始 5 类：fall/jump/sit/stand/walk；**stand→sit 合并**（`convert_wifall.py:33-34`） | `convert_wifall.py:159` |
| `losnlos_cache.npz`（3.86 MB） | `X` | (401, 200, 64) float16 | LOS/NLOS 已按 320→100 Hz 重采样并切 200 帧窗 | `convert_losnlos.py:53,152` |
| | `act` | (401,) int8 | 索引到 `act_names`（6 类：sit/fall/lie/walk/turn/squat） | `convert_losnlos.py:152`；实测 `act_names` |
| | `env` | (401,) int8，0/1/2 | 索引到 `env_names`（实测 `['LOS','LOS2','NLOS']`） | `convert_losnlos.py:152-155` |
| | `subj` | (401,) int16 | 12 名受试者（实测 {1,2,3,4,11,12,13,14,21,22,23,24}） | `convert_losnlos.py:153` |
| | `trial` | (401,) `<U21` | 原始 trial 标识 | `convert_losnlos.py:153` |
| | `act_names` / `env_names` | (6,) `<U5` / (3,) `<U4` | 类名 / 环境名 | `convert_losnlos.py:154-155` |
| | `src_hz` / `tgt_hz` | 标量 float64，实测 320.0 / 100.0 | 源/目标采样率 | `convert_losnlos.py:157` |

> **WiFall 不属于 `unified_dataset` 的 4 个训练数据源**，只被 `run_super.py:38` / `run_super2.py:31` 单独加载做跨数据集评测。
> 3DO 缓存里的 `amp` 已是 400 帧窗，`load_3do()` 再用 `WIN=200` 二次切窗 → 每个样本出 2 个训练窗（`unified_dataset.py:128-137`）。

---

## 4. `unified_dataset.py` 标签空间与映射

### 4.1 9 类统一标签（`unified_dataset.py:29-34`）

| 索引 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|---|
| `UNIFIED` | empty | walk | run | turn | jump | wave | squat | fall | sit |
| `UNIFIED_CN` | 无人 | 行走 | 跑步 | 转身 | 跳跃 | 挥手 | 蹲下 | 跌倒 | 坐着 |

- `U2I = {名字: 索引}`（`unified_dataset.py:33`），`N_CLASS = 9`（`:34`）。
- 产品侧同一套中文表另有一份：`watchman_seed\seed_core.py:28-29`（数值与顺序完全一致）。

### 4.2 各数据集 → 统一标签的映射

| 映射表 | 定义处 | 内容 | 使用处 / 备注 |
|---|---|---|---|
| `OUR_MAP` | `unified_dataset.py:37-38` | 目录名→统一标签：empty/walk/run/turn/jump/wave/squat/fall（**8 个，无 sit**） | `load_ours()` `:98` |
| `D3_MAP` | `:40` | `{"b":"walk","l":"fall","s":"sit"}` | **全仓无任何引用**（仅定义处出现）→ 用途**代码未定义**；`load_3do()` 实际用的是 `a2u = {0:walk,1:fall,2:sit}`（`:126`） |
| `ESP_MAP` | `:42-43` | `{1:run, 2:walk, 3:jump, 4:squat, 5:wave, 6:turn, 7:fall}`（**7 个，无 empty/sit**） | `load_espfi()` `:156`；`:41` 注释称"README 有错，此处为实测正确映射" |
| `LOSNLOS_MAP` | `:53-54` | `{sit, fall, walk, turn, squat}`（**5 个**）；`lie` 故意丢弃（`:52` 注释"2 秒窗无法与 fall 区分"） | `load_losnlos()` `:208`；实测 62 条 lie 被跳过 |

### 4.3 9 类 × 4 数据集覆盖矩阵

（✓ = 该数据集提供；— = 不提供；依据：上表 4 个映射表 + 缓存实测类别）

| 统一类 | 我们 (P1+P2 CSV) | 3DO | ESP-Fi | LOS/NLOS | 提供该类的数据集数 |
|---|---|---|---|---|---|
| empty 无人 | ✓ | — | — | — | 1 |
| walk 行走 | ✓ | ✓ | ✓ | ✓ | 4 |
| run 跑步 | ✓ | — | ✓ | — | 2 |
| turn 转身 | ✓ | — | ✓ | ✓ | 3 |
| jump 跳跃 | ✓ | — | ✓ | — | 2 |
| wave 挥手 | ✓ | — | ✓ | — | 2 |
| squat 蹲下 | ✓ | — | ✓ | ✓ | 3 |
| fall 跌倒 | ✓ | ✓（lie 映射） | ✓ | ✓ | 4 |
| sit 坐着 | **—** | ✓ | — | ✓ | 2 |

> 注意：我们的自采数据 **没有 sit 类**（CSV 实测 8 类），而 `cv_finetune.py:38` 的 `USE` 列表里却写了 `sit`/`stand`；
> `sit` 在统一训练集里只由 3DO + LOS/NLOS 提供。`stand` 在 9 类里**不存在**，`cv_finetune.py:39` 注释说明归入"坐着"。

### 4.4 各数据源窗口数（按代码公式核算）

| 数据集 | 样本/文件 | 每样本窗口数 | 窗口数 | 计算依据 |
|---|---|---|---|---|
| 我们 (P1+P2) | 540 个 CSV，1,118,034 帧 | 每文件 `(T÷2 - 200)//200 + 1` | **2687** | `unified_dataset.py:79-86,105`；`DS_OUR=2` `:56` |
| 3DO | 3733 段 × 400 帧 | 2 | **7466** | `:117-141`，`DS_3DO=1` `:57` |
| ESP-Fi | 2240 段 × 950 帧 | 4 | **8960** | `:144-169`，`DS_ESP=1` `:58` |
| LOS/NLOS | 401 段（lie 62 条被丢 → 339） | 1 | **339** | `:190-219` |
| **合计** | | | **19,452** | |

> `super_model.py:7` 注释写"= 19,456 窗口"，与本字典核算的 19,452 差 4。差异原因**未核到**
> （`load_csi_csv` 的 `dropna`（`csi_io.py:89`）可能再丢个别行；也可能是数据增补前的旧数字）。**以实际运行为准。**

---

## 5. 域编号 0~11

域名表在 `unified_dataset.py:266-268`，域号生成逻辑在 `load_ours/load_3do/load_espfi/load_losnlos`：

| 域号 | 名称 | 生成规则 | 代码依据 | 样本数（窗口数）实测 |
|---|---|---|---|---|
| 0 | 我们P1 | `DOM_P1 = 0` | `:96-97` | 按 session 分 |
| 1 | 我们P2 | `DOM_P2 = 1` | `:96-97` | 按 session 分 |
| 2 / 3 / 4 | 3DO-d1 / d2 / d3 | `2 + day`（day∈{0,1,2}） | `:137` | 1224 / 1408 / 1101（窗口 2448 / 2816 / 2202） |
| 5 / 6 / 7 / 8 | ESP-e1 … e4（名称表） | 代码为 `5 + min(env,3)`（`env` 实测 1~4） | `:165` | **域 5 = 0**；6 / 7 / 8 = 560 / 560 / 1120（窗口 2240 / 2240 / 4480） |
| 9 / 10 / 11 | LOS-E1 / LOS-E2 / NLOS-E3 | `9 + env`（`LOSNLOS_DOM_BASE = 9`，env∈{0,1,2}） | `:51, :213` | 141 / 130 / 130（1 样本=1 窗口） |

> 3DO 每样本出 2 窗（400 帧 → 2×200），ESP 每样本出 4 窗（950 帧 → 4×200），故样本数×倍率 = 窗口数；

> ⚠ **已知不一致（域 5 空置）**：`dnames` 注释把 5~8 命名为 ESP-e1~e4，但实际公式 `5 + min(env,3)` 在 `env=1..4` 时得到 **6,7,8,8**：
> 域 5 永远取不到，`env=3` 与 `env=4` 都落到域 8（发生合并）。若按名称表的本意应为 `4 + env` 或 `5 + min(env-1,3)`（这两种写法实测均得到 5/6/7/8 各 560）。
> 该公式是否为 bug **代码未定义/未核到**；本字典只如实记录实际行为。

---

## 6. 窗口化、归一化与模型输入

| 步骤 | 规则 | 依据 |
|---|---|---|
| 子载波对齐 | 补零/裁剪到 `N_SUB = 64`（`52 → 64` 补 12 个零；`>64` 截断） | `unified_dataset.py:46,68-76` |
| 降采样 | `a = amp[::ds]`；ours ds=2、3DO/ESP ds=1 | `:56-58,79-86` |
| 切窗 | 非重叠，窗长 `WIN = 200` 帧；`n = (T - WIN)//WIN + 1`，不足一窗返回 `None` | `:49,79-86` |
| 归一化 | CSI-Bench 逐时刻子载波**功率归一化**：`x² / (Σx² + 1e-9)`，使每个时刻能量和为 1 | `:61-65` |
| Dataset 输出 | `[1, K, T]`（`unsqueeze(0).permute(0,2,1)`）+ `label` + `domain`，且 **domain 返回两遍** | `:173-187` |
| 线上推理 | 同一套归一化后转 `[1,1,K,T]` | `seed_core.py:194-200` |
| 模型输入张量 | `[1, 1, 64, 200]`（batch,K=64,T=200） | 由上述两步合成；`seed_core.py:161-163` 从 checkpoint 读 `n_sub/n_class` |

---

## 7. `watchman_seed\data\chain.db`（见证链）

### 7.1 表结构（`seed_core.py:42-45`）

```sql
CREATE TABLE IF NOT EXISTS events(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,          -- 写入时刻，"%Y-%m-%dT%H:%M:%S"
    kind TEXT NOT NULL,        -- 事件类型（字符串，无枚举约束）
    payload TEXT NOT NULL,     -- 规范化 JSON：sort_keys + 紧凑分隔符 + ensure_ascii=False
    prev_hash TEXT NOT NULL,   -- 上一条 hash；首条为 "GENESIS"
    hash TEXT NOT NULL         -- sha256(prev_hash + "|" + ts + "|" + kind + "|" + payload)
)
```

- 哈希算法：`seed_core.py:37`（类注释）、`:58-59`（写入）、`:73-74`（校验时重算）。
- `payload` 规范化：`_canon()`，`json.dumps(..., ensure_ascii=False, sort_keys=True, separators=(",",":"))`（`:32-34`）。
- `verify()` 逐行校验 `prev_hash` 链接与 `hash` 重算值，返回 `{ok, length, first_bad_id, head}`（`:66-79`）；
  `head` 为最后一条 hash 的前 16 字符 + "…"。
- 写入方法 `add(kind, payload)`（`:54-64`）；读取 `tail(n=20)`（`:81-87`）。
- `kind` 取值：**代码未定义枚举**，由调用方自由传字符串。实测现有库中为 `sense`(3231)、`service_start`(16)；
  自测脚本用 `predict` / `calibration` / `tamper_test`（`watchman_seed\selftest.py:138-144`）。

### 7.2 实际数据（2026-11-14 21:15 实测）

| 项 | 值 |
|---|---|
| 行数 | 3247（**另一个采集进程仍在持续写入**，会继续增长） |
| 时间范围 | 2026-11-14T19:36:54 ~ 2026-11-14T21:14:54 |
| 完整性 | `WitnessChain().verify()` → `ok=True, first_bad_id=None` |
| 默认写入方 | `seed_api.py:22`、`mqtt_bridge.py:58`、`seed_mcp.py:17`、`serial_ingest.py:49`（都用默认路径 `data\chain.db`） |

> 注意：旧版自测曾把 `selftest_chain.db` 的 1 号行改坏（`data\selftest_chain.db` 仍在，12 行，已无脚本引用）；
> 真实链 `chain.db` 当前校验通过。

---

## 8. `watchman_seed\data\vectors.npz`（嵌入向量库）

结构由 `VectorStore` 定义（`seed_core.py:90-143`）：

```python
# 保存：np.savez(path, vecs=<ndarray>, meta=<np.array(json字符串)>)
vecs : (n, D) float32        # 每行一个 CSI 嵌入；D = 模型嵌入维度
meta : 0 维数组，元素是一条 JSON 字符串
       json 解析后为 list[{"ts": "...", "label": "...", "id": int}, ...]  # 与 vecs 行序一一对应
```

| 项 | 值 | 依据 |
|---|---|---|
| 默认路径 | `watchman_seed\data\vectors.npz`（**当前不存在，首次 add 时创建**） | `seed_core.py:92,113` |
| `vecs` 形状 | `(n, D)`；**实测 D = 128**（自测库 `selftest_vectors.npz` 为 `(6,128) float32`，线上 `live_state.json` 的 `embedding` 也是 128 个浮点） | 实测；`seed_core.py:97,113` |
| `meta` 元素 | `{ts, label, id}`，`id` 从 0 递增 | `seed_core.py:111-112` |
| 检索 | 余弦相似度 kNN，返回 `{id, ts, label, score}` | `:117-127` |
| 漂移 | 与最近 5 条 `label=="基线"` 的向量求余弦距离：`drift = 1 - mean(cos)` | `:129-140` |
| 维度一致性 | `add()` 断言新向量维度等于库内维度 | `:109` |

> ⚠ **文档与实测不一致**：`seed_core.py:6` 的模块 docstring 写"**80 维嵌入**"，实测线上/自测嵌入均为 **128 维**。
> 以实测为准（128）；80 这个数字在当前代码路径下找不到依据（**未核到**）。

---

## 9. 代码未定义 / 未核到（集中清单）

以下内容本字典**不给结论**，只标注状态，避免后人把猜测当事实：

1. 12 个恒零子载波的物理身份（DC / guard / null 各是哪几个）——`collect.py` 只做定长补零，未标注；**代码未定义**。
2. 少数帧（200 行抽检中的 3 行）在 27/28/29 额外为零的原因——**代码未定义**（疑为短包补零）。
3. 3DO 源采样率——`convert_3do.py` 未记录源 Hz；`unified_dataset.py:128` 注释称"400 帧已经是 100Hz"，但该注释同时写"再降 2 倍"，与 `DS_3DO = 1` 矛盾；**以代码 `DS_3DO=1` 为准，源采样率未核到**。
4. `D3_MAP` 的用途——定义于 `unified_dataset.py:40` 但全仓无引用；**代码未定义**。
5. ESP 域号公式意图——`5 + min(env,3)` 导致域 5 空置、env3/4 合并（见 §5）；**代码未定义**这是否有意。
6. `3do_cache` 的 `pos` 字段语义——实测全 0，转换脚本只写入未使用；**代码未定义**。
7. `raw\*_report.csv` 的实际产出——`collect.py:288` 会写，但实测 0 个；**未核到**。
8. 自采 CSV 的真实采样率标定——代码按 200 Hz 名义值处理，未做硬件时基校准；**实际采样率 202.7~222.4 Hz（实测）**，官方口径未定义。
9. 训练窗口总数 19,456（`super_model.py:7` 注释）与本字典核算 19,452 的 4 窗差异——**未核到**。
10. `Watchman` 的"80 维嵌入"（`seed_core.py:6` docstring）与实测 128 维的差异——**未核到**，以实测 128 为准。
11. `csi_io.py:19` docstring 的 5 返回值写法——**与实现不符**，以实现（4 元组）为准。

---

## 10. 已知不一致速查表（代码 vs 注释/文档）

| # | 位置 | 说法 A | 说法 B（更可信） |
|---|---|---|---|
| 1 | `csi_io.py:19` vs `:77-116` | docstring：5 个返回值 | 实现：4 元组 `(ts,rssi,amp,phase)` |
| 2 | `seed_core.py:6` vs 实测 | "80 维嵌入" | 实测 128 维 |
| 3 | `unified_dataset.py:128` vs `:57` | 注释"再降 2 倍" | 实现 `DS_3DO = 1`（不降） |
| 4 | `unified_dataset.py:165` vs `:266-268` | 域名表 ESP-e1..e4 = 5..8 | 公式实际给 6,7,8,8（域 5 空置） |
| 5 | `collect.py:20` vs 实际文件名 | `raw/<session>_<label>_001.csv` | 实际 session 只有 p1/p2 |
| 6 | `unified_dataset.py:40` `D3_MAP` | 定义 b/l/s→walk/fall/sit | 无引用，`load_3do` 用 a2u（`:126`） |
| 7 | `super_model.py:7` vs 核算 | 19,456 窗口 | 核算 19,452 窗口 |

---

## 11. 维护约定

1. 本字典任何一行若要修改，必须在同行给出**可核对的文件:行号或实测命令**；查不到依据就写"代码未定义/未核到"。
2. 私有数据（`private\face_pairs`）**不得**出现在本文档的数据表统计中，只允许出现"已剥离"这一事实与去向。
3. 采样率、子载波数、类别空间、域编号这 4 项一旦改动（代码或数据），必须同步更新 §2.2 / §2.3 / §4 / §5，并在 `审计\修复记录.md` 留痕。
