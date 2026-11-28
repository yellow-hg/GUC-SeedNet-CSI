# learning/ —— 自学习闭环（模型治理）

> 只存**嵌入 + 元数据**，不存原始 CSI；全程 CPU；候选不自动上线，必须过门槛。

## 文件

| 文件 | 作用 |
|---|---|
| `common.py` | 路径、CFG、npz/json 原子读写、按段分组切分、泄漏断言、macro-F1/FPR |
| `collect_samples.py` | 在线样本池（按日 npz、哈希去重、5 万上限、时间淘汰） |
| `drift_monitor.py` | 每日漂移（马氏距离/置信/拒识率/房间量）→ `data/drift_alerts.json` |
| `auto_label.py` | 高置信三票 → `train_pool/auto_*`；低置信 → `to_label/queue_*`；人工回填 |
| `nightly_retrain.py` | 夜间重训线性头；段分组 + 双重泄漏断言；产出候选 |
| `model_registry.py` | 注册表（version/metrics/current），保留 3 版，一键回滚 |
| `auto_promote.py` | 准入闸门（F1+1pt、FPR 不升、泄漏 PASS）；拒绝进 rejected/ |
| `audit_report.py` | 每日自检报告 `data/daily_report/YYYY-MM-DD.md` |
| `smoke_test.py` | 合成数据端到端冒烟（隔离目录，不污染生产数据） |

## 手动触发

```bash
cd learning
# 0) 初始化基线（用原始训练嵌入）
python drift_monitor.py --set-baseline ../csi_firmware/tools/raw/base_emb.npz   # 需含 emb,label,seg_id
# 1) 采集一条（stdin JSONL，字段见 README 末尾）
echo '{"embedding":[...128...],"pred":3,"conf":0.97,"seg_id":"p1_walk_001","room":"P1","model_version":"v3","votes":3,"abstain":false}' | python collect_samples.py --stdin
# 2) 每日流程
python collect_samples.py --stats
python drift_monitor.py --check
python auto_label.py --run
# 3) 夜间（或手动）
python nightly_retrain.py --base-npz ../csi_firmware/tools/raw/base_emb.npz
python auto_promote.py            # 过门槛才会注册为 current
python audit_report.py
```

## 回滚

```bash
python model_registry.py --list          # 看版本与 current
python model_registry.py --rollback 1    # 切回上一版（瞬时，不重训）
python model_registry.py --rollback 2    # 再往前一版
```

回滚只改注册表 `current`，不改文件、不停服务；服务端读到 current 后加载对应权重即可。

## 准入规则（硬性）

候选 `onsite_head_candidate.npz` 必须同时满足：

1. 固定留出集 macro-F1 **≥ 现行 + 1.0 个点**；
2. 跌倒类**误报率不升**；
3. 泄漏断言通过：**段互斥**（同一 seg_id 不跨侧）且**窗口哈希互斥**（train∩test=∅）。

否则：候选复制到 `data/rejected/<version>.npz`，原因写入同名 `.json`；`current` 不变。

## 数据格式

`data/online_pool/YYYY-MM-DD.npz` 字段：`emb(N,128 f32)`、`pred`、`conf`、`ts`、`room`、
`model_version`、`votes`、`abstain`、`seg_id`、`sample_hash`。
`data/train_pool/*.npz`：`emb`、`label`、`weight`、`seg_id`、`room`、`source`、`labeled_by_model`（auto）。
`data/to_label/queue_*.jsonl`：待人工确认（含 sample_hash，供回填）。

## 环境变量

- `LEARNING_DATA=/path/to/data`：覆盖数据根目录（测试/多实例用）。
- 全部脚本 `--help` 可见参数；`smoke_test.py` 不写生产目录。
