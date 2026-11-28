# 自学习闭环（Self-Learning Loop）· 设计与运维

> 目标：让 Pi 5 上的系统具备**自主学习 + 自动校验 + 自动回滚**，而不是自动上线。
> 原则：**候选必须过门槛才可能上线**；自动标注只用"上一个稳定版"的模型；全程 CPU。

## 1 闭环图

```
                    ┌──────────────── 白天（服务）────────────────┐
 推理窗 ──► collect_samples.py ──► data/online_pool/YYYY-MM-DD.npz（只有嵌入+元数据，不存原始 CSI）
                    │                        │
                    │                        ├─► drift_monitor.py（每日）──► data/drift_alerts.json
                    │                        │        └─ /health: drift_warning=true；看板黄条"该重新校准了"
                    │                        ▼
                    └────────────► auto_label.py（每日）
                                      ├─ conf≥0.95 且三票一致 且 model_version==current → data/train_pool/auto_*.npz（source=auto）
                                      └─ conf<0.5 或拒识 → data/to_label/queue_*.jsonl（人工确认 → source=human）

  03:00 cron ──► nightly_retrain.py
                    ├─ 原始训练集嵌入 + 已确认在线样本（human 权重 1.0 / auto 0.5）
                    ├─ 按段分组切分 + 段互斥断言 + 窗口哈希互斥断言
                    ├─ 训练线性头（128→9，numpy softmax，CPU 秒级）
                    └─ data/nightly/onsite_head_candidate.npz（候选，不自动上线）

  auto_promote.py（唯一上线通道）
        ├─ 门槛：macro-F1 ≥ 现行+1.0 点 / FPR 不升 / 泄漏断言通过
        ├─ 通过 → model_registry 注册为 current，保留最近 3 版
        └─ 拒绝 → data/rejected/<version>.{npz,json}（原因留档）

  audit_report.py（每日）──► data/daily_report/YYYY-MM-DD.md
```

## 2 参数（`learning/common.py::CFG`）

| 参数 | 默认 | 说明 |
|---|---|---|
| capacity | 50000 | 在线池上限，超出按时间淘汰最旧文件/行 |
| conf_auto / votes_auto | 0.95 / 3 | 自动标注：置信阈值 + 三票一致 |
| conf_low | 0.50 | 低于此值进人工队列 |
| drift_conf_drop | 0.15 | 平均置信下降 >15% 触发 |
| drift_reject_rate | 0.40 | 拒识率 >40% 触发 |
| promote_f1_gain | 0.01 | 准入：macro-F1 至少 +1.0 个点 |
| keep_versions | 3 | 保留最近 3 个版本 |
| human_weight / auto_weight | 1.0 / 0.5 | 训练权重：人类标注更高 |

## 3 每日/夜间任务

```cron
# 每天 02:50 标注与漂移，03:00 重训，03:10 准入与报告
50 2 * * * cd /home/pi/watchman/learning && python auto_label.py --run >> logs/auto_label.log 2>&1
55 2 * * * cd /home/pi/watchman/learning && python drift_monitor.py --check >> logs/drift.log 2>&1
0  3 * * * cd /home/pi/watchman/learning && python nightly_retrain.py >> logs/nightly.log 2>&1
10 3 * * * cd /home/pi/watchman/learning && python auto_promote.py >> logs/promote.log 2>&1
20 3 * * * cd /home/pi/watchman/learning && python audit_report.py >> logs/report.log 2>&1
```

- **断点可恢复**：`nightly_retrain.py` 把阶段写入 `data/nightly/state.json`，重跑幂等；任何异常被捕获并以 `status=failed` 记录，服务进程不受影响。
- **资源**：线性头训练为 numpy softmax（128×9），5k–50k 样本在 Pi 5 上秒级完成；完整夜间任务（含 IO 与断言）远低于 3 分钟。

## 4 风险与对策

1. **自我循环（self-training 漂移）**：自动标注只接受 `model_version == registry.current` 的样本，杜绝"新模型标自己的数据再上线"；`auto_manifest.json` 记录每批标注所用模型。
2. **分布漂移下的错误晋升**：准入门槛含 FPR 不升，且候选只在固定留出集上比较；宁可拒绝，不自动上线。
3. **隐私**：在线池只存 128 维嵌入与元数据，**不存原始 CSI**；每日报告不含任何可识别信息。
4. **夜间失败**：状态机记录错误；白天继续用当前模型；次日可 `--force` 重跑。
5. **回滚**：`python model_registry.py --rollback 1` 立刻切回上一版（不依赖重训）。

## 5 自检报告样例

```markdown
# 每日自检报告 · 2026-11-19

- 当日窗口数：**300**
- 各房间调用量：{"P1": 300}
- 预测类别分布：{"0": 34, "1": 33, ..., "8": 33}（其中判为跌倒 33 次，含误报，需人工复核）
- 平均置信：0.7821；拒识率：7.33%
- 模型版本分布：{"v0": 300}
- 漂移状态：**ok**
- 夜间任务：candidate_ready（version=onsite_20261119_240）
- 当前模型：v0
- 注册版本数：2
```

## 6 验收对照

| 要求 | 实现 |
|---|---|
| 在线池、去重、5 万上限、不存原始 CSI | `collect_samples.py`（sha1(嵌入3位小数+段ID) 去重；按时间淘汰；只存 emb/metadata） |
| 每日漂移三指标 + 触发三条件 + /health + 看板 | `drift_monitor.py`（马氏距离 p99、置信降幅、拒识率） |
| 高置信自动标注 / 低置信队列 / 版本防循环 | `auto_label.py`（source=auto/human、labeled_by_model、manifest） |
| 夜间重训、段互斥断言、候选不直接上线 | `nightly_retrain.py`（group_split + segment/hash 双重断言 + candidate） |
| 注册表、准入规则、保留 3 版、一键回滚 | `model_registry.py` / `auto_promote.py`（F1+1pt、FPR 不升、泄漏 PASS） |
| 每日自检报告 | `audit_report.py` |
| 不自动上线未对照模型 | `auto_promote.py` 为唯一通道，且任何断言失败即 reject |
| 断点可恢复、失败不影响白天 | 状态文件 + 异常捕获 + 幂等 rerun |
| 全程 CPU、Pi5 单次 <3 分钟 | numpy softmax，无 GPU 依赖 |

*实测：`learning/smoke_test.py` 端到端 PASS（采集 300 → 漂移 → 标注 → 重训 → 准入 → 回滚 → 报告）。*
