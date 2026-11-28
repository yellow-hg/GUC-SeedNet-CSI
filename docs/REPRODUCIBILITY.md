# 可复现性说明

> 版本 2.0.0 · 2026-11-15
> 本文给出**逐条可执行命令**，与论文的"可复现声明"一致；所有被引用的数字都对应
> [`RESULTS.md`](RESULTS.md) 的编号。

---

## 1. 环境

| 项 | 值 |
|---|---|
| OS | Windows 11（开发机）；CI 另跑 ubuntu-latest |
| Python | 3.12.6 |
| 深度学习 | `torch 2.14.1+cu126`（venv: `<repo>\.venv-gpu`） |
| 依赖锁定 | `requirements.lock`（`pip freeze`）；训练依赖另见 `requirements-train.txt` |
| GPU | NVIDIA RTX 4060 Laptop（CUDA 可用时脚本自动用 `cuda`，否则 `cpu`） |
| 关键库 | numpy / scikit-learn / python-docx / onnx + onnxruntime / fastapi / pydantic |

换机器时设置 `WATCHMAN_ROOT` 指向仓库根目录即可（`config.py`、`run_all_checks.py`、
`privacy_audit.py`、`make_journal_docx.py` 均支持）。

## 2. 数据前置

| 数据 | 位置 | 说明 |
|---|---|---|
| 自采 540 段 | `csi_firmware/tools/raw/p{1,2}_*.csv` | 未随仓库分发（伦理）；从项目内部获取 |
| 3DO 缓存 | `refs/3do_cache.npz` | `convert_3do.py` 生成（需原始 3DO） |
| ESP-Fi 缓存 | `refs/espfi_cache.npz` | `build_espfi_cache.py` 生成 |
| LOS/NLOS 缓存 | `refs/losnlos_cache.npz` | `convert_losnlos.py` 生成（需 `csiread`） |
| WiFall 缓存 | `refs/wifall_cache.npz` | `convert_wifall.py` 生成 |
| 模型 | `csi_firmware/tools/raw/*.pth` | 不随仓库分发（见 `.gitignore`） |
| ONNX | `raw/seednet_final.onnx` + `.onnx.data` | 两文件必须同目录 |

## 3. 论文数字 → 复现命令

| 编号 | 数字 | 命令 | 产出 |
|---|---|---|---|
| E1/E2/E3/E4 | 72.6 / 71.4 / 8.0 / 20.9 | `python csi_firmware/tools/clean_protocol.py --folds 5 --epochs 8 --seed 0` | `raw/clean_protocol_results.json` |
| E18（替代 E5） | 38.6 ± 1.3（n=3 seeds） | `python csi_firmware/tools/clean_protocol.py --protocol C --seeds 0 17 42` | `raw/clean_protocol_results.json`（`C_cross_day`） |
| E6 | 22.4 / 22.2 / 40.4 基线 | 同上（写入各协议 `majority_baseline`） | 同上 |
| E7 | 32.9 ± 3.3 | `python csi_firmware/tools/loso_cnn.py` | `raw/loso_cnn_results.json` |
| E8/E9 | 540 段 / 199.5–245.2 Hz | `python csi_firmware/tools/clean_protocol.py --quick`（加载时打印） | stdout |
| E10 | 跌倒 F1 0.94 | `python csi_firmware/tools/cross_position.py` | `_cross_log.txt` |
| E11 | 幅度闸门 96.3% | `python csi_firmware/tools/amplitude_gate.py` | `raw/amp_baseline.json` |
| E12 | 校准 0→100% | `python csi_firmware/tools/calibrate_now.py` | 设备端；日志 |
| E13 | 种子方差 ±1.7 | `python csi_firmware/tools/run_super2.py` | 多种子结果 |
| E14 | ¥100 | 采购记录 | — |
| E15 | 符号翻转 | `_cross_log.txt` + `11-完整实验报告.md` §二 | — |
| E7 备用 | 校准 ECE 0.318→0.079 | `python csi_firmware/tools/calibration_eval.py` | `raw/calibration_results.json` |
| ONNX | 对拍误差 <1e-3 | `python csi_firmware/tools/parity_onnx.py` | `raw/onnx_parity.json` |

> 引用规则见 `RESULTS.md` §5；未登记的数字不得进入论文/答辩稿。

## 4. 论文版式复现

```bash
python tools/make_journal_docx.py --all      # 10 篇 md -> docx（覆盖同名文件）
python tools/make_journal_docx.py --check    # 校验 md↔docx 内容/顺序/禁词/栏数
```

内容比对口径：md 纯文本（去 `#`/`**`/`` ` ``/`*`/`|`/`---`）与 docx 段落做**多重集 + 顺序**
比对，差异必须为 0；表格单元格单独比对；生成的表题（`TABLE I`/`表 N`）挂在
`JournalCaption` 样式上，比对时按样式排除。

## 5. 运行间方差（必读，直接影响 41.1% 的引用方式）

2026-11-15 在固定 seed=0 下实测 3DO 跨天协议（`protocol_C`）：

| 运行条件 | 准确率 |
|---|---|
| 旧 JSON（2026-11-14，非确定性） | 41.1% |
| 非确定性复跑 #1（seed=0） | 39.0% |
| 非确定性探针 run1（seed=0） | 41.19% |
| 非确定性探针 run2（**同 seed=0**） | 38.65% |
| 非确定性探针 run3（seed=1） | 37.83% |
| 固定 cuDNN 后 seed=0（deterministic=True） | 39.51%（多次同值） |
| **固定 cuDNN + 3 seeds（0/17/42）** | **38.57% ± 1.29%（39.51 / 39.10 / 37.10）** |

结论：

1. 未固定 cuDNN 时，**同一 seed 两次运行可差 2.5 个百分点**；
2. 固定 cuDNN 后同种子逐位可复现；旧 E5 的 41.1% 是"单次运行抽样"，**已撤回**；
3. 现行引用值为 **E18：38.6% ± 1.3（n=3 seeds）**，论文一律引用该值；
4. `C_cross_day` 保留 `history.superseded=true` 与旧单次值，便于审计追溯。

证据文件：`raw/clean_protocol_variance.json`、`raw/clean_protocol_results.before_20261115.json`、
`results/` 下的评测 JSON。

## 6. 门禁与测试

```bash
make check
# = python tools/run_all_checks.py
#   + python -m pytest tests/ -q
```

10 项门禁（见 `CONTRIBUTING.md` §2）。CI：`.github/workflows/ci.yml` 在
Windows / ubuntu 上跑门禁；ubuntu 轻量作业用 `--skip onnx_parity` 跳过需要 GPU/torch 的对拍。

## 7. 已知不可复现/待补项

| 项 | 状态 | 原因 |
|---|---|---|
| K=20 现场微调 70.99% | **E17** | 见 `RESULTS.md`；无独立测试集，不得外推 |
| 跨人 RF-LOSO 50.4% | **撤回** | 无对应运行记录（`_loso_log.txt` 实测 47.72/48.03） |
| 树莓派端延迟 | **未实测** | 仅有 PC 中位 6.4~8.2 ms/窗；Pi 端不作承诺 |
| 长期部署（数日以上） | **未做** | 现场校准只做了受控两点验证（E12） |
| 镜像校正端到端 | **未实现** | 代码中无对应模块（论文声明为 proposed, not validated） |
