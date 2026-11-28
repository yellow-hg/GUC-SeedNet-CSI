# 贡献指南

本仓库是一个**以可复现性为第一约束**的科研工程项目。提交之前请先读第四节"不可做"。

---

## 1. 环境

```bash
python --version        # 3.12.x（作者环境 Windows；Linux/macOS 同样适用）
pip install -r requirements-train.txt   # 训练/评估依赖
pip install -r requirements-dev.txt     # pytest / httpx（测试用）
```

运行时依赖锁定在 `requirements.lock`（`pip freeze` 导出）。**不要**把机器相关的绝对路径写进代码：
新增路径请走 `csi_firmware/tools/config.py`（根路径支持 `WATCHMAN_ROOT` 环境变量）。

## 2. 提交前必须跑门禁

```bash
make check
# 等价于：
python tools/run_all_checks.py      # 10 项自检，全绿 exit 0
python -m pytest tests/ -q          # REST 隐私契约测试
```

门禁检查项（任何一项失败都必须修复）。CI 只跑不依赖未入库训练产物的子集
（`--skip onnx_parity,leakage_guard,leak_artifacts`），**本地备齐数据后应全量跑**：

| # | 检查 | 说明 |
|---|---|---|
| 1 | `py_compile` | 全部 .py 语法编译 |
| 2 | `onnx_parity` | ONNX vs torch 对拍 PASS 且写 `raw/onnx_parity.json` |
| 3 | `ssot_forbidden` | 全库禁用口径扫描（四类已作废数值，清单见 `docs/RESULTS.md` §2） |
| 4 | `leakage_guard` | `clean_protocol` 26 条泄漏断言 + 注入自测全部 passed |
| 5 | `leak_artifacts` | `adapt_compare_results.json` 与 `clean_protocol_results.json` 均含 `leak_checks` 且 `all_assertions_passed=true` |
| 6 | `pytest` | REST 白名单/响应模型契约 |
| 7 | `privacy_api` | TestClient 级验证：`/predict` 不含 embedding/probs/coherence |
| 8 | `git_clean` | `git status --porcelain` 为空（本地调试可 `--allow-dirty`） |

## 3. 提交规范（Conventional Commits）

```
<type>(<scope>): <subject>

type: feat | fix | docs | test | refactor | chore | perf
scope: firmware | tools | watchman | app | deploy | docs | ci
```

示例：

```
feat(watchman): strip embedding/probs from /predict via PredictOut whitelist
fix(tools): make clean_protocol deterministic (cudnn.deterministic=True)
docs(results): register the K=20 adaptation number with its protocol
```

一个提交只做一件事；改动数字时必须同时更新 `docs/RESULTS.md` 与其引用处。

## 4. 数据与隐私：不可做

1. **不得提交任何自采数据**：`csi_firmware/tools/raw/*.csv`、`*.npz` 与训练中间产物
   已被 `.gitignore` 排除。需要共享数据 → 走单独的伦理审批与数据发布流程。
   推理必需的少量权重仅放行 `csi_firmware/tools/raw/README-models.md` 白名单内的文件。
2. **不得提交人脸/摄像头资产**：`private/` 目录（198 JPG + 198 配对数组）已被
   `.gitignore` 排除，且**永远不得**进入 GitHub/Gitee/网盘/答辩材料/PPT/论文附录。
3. **不得提交密钥**：`watchman_seed/notify_config.json`（微信 webhook / ServerChen key）
   不在版本控制内；禁止硬编码。
4. **不得把论文数字写死在代码注释里**：任何对外数字必须来自
   `docs/RESULTS.md`（带编号）；新增数字先登记再引用。
5. **不得写绝对化隐私结论**：统一表述为"本文未做重识别攻击实验，故不作安全性结论"。

## 5. 文档改动流程

- 改数字：先改 `docs/RESULTS.md` 的登记行，再改引用它的文档。
- 改架构/接口：同步 `docs/ARCHITECTURE.md` 与 `tests/` 里的契约测试。
- 不要提交论文、工作记录、审计报告或任何内部资料——这些不随本仓库分发。

## 6. 报告问题

- 复现失败：请附 `python tools/run_all_checks.py` 的完整输出与 `raw/*.json` 中的对应结果文件。
- 行为差异：先对照 `docs/REPRODUCIBILITY.md` 的"运行间方差"一节（3DO 跨天存在 ±2.5 点波动）。
