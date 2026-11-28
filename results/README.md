# results/ 索引

> 每个 run 一个目录：`config.json`（参数）、`ckpt.pt`（权重+源域统计+切分）、`history.json`（验证曲线）、`test_metrics.json`（测试指标）。

## 已完成的 run

| 目录 | 内容 | 关键结果 |
|---|---|---|
| `indomain_erm` | 四数据集联合、纯 ERM、4 通道、width 24 | SW 71.6 / ESP-Fi 51.2 / LOS 61.7 / 3DO 100 |
| `indomain_v2` | 四数据集联合、DANN+SupCon、60 epochs | SW 56.8 / ESP-Fi 51.8 / LOS 68.3 / 3DO 100 |
| `indomain_common4` | 三数据集 common4 联合、25 epochs | SW 84.4 / ESP-Fi 83.3 / LOS 76.9 |
| `indomain_common4_s1/s2` | common4 额外 seeds（进行中/已完成） | 用于 3-seed 方差 |
| `espfi_ch4_erm` | ESP-Fi 单数据集、4 通道、ERM | 75.0（maxprob 77.7） |
| `espfi_ch1_erm` | ESP-Fi 单数据集、1 通道、ERM | 33.0 |
| `lodo_sw` / `lodo_espfi` / `lodo_losnlos` | 全标签 LODO | 30.0 / 23.2 / 37.7 |
| `lodo_3do` | 全标签 LODO 3DO | 31.4 |
| `lodo_common4_sw/espfi/losnlos` | common4 LODO | 41.7 / 43.9 / 42.7 |
| `espfi_env4` | ESP-Fi 留一环境 4 | 67.5（recenter 71.1） |
| `espfi_loso1` | ESP-Fi 留一受试者 1（单折） | 87.1 |
| `3do_day3` | 3DO 留一天 d3 | 93.3 |
| `sw_p03` | SW → P03 换房间 | 61.5（proto 63.1） |

## 评测输出

- `results/eval_final/`：共同 4 类 + 域内 TTA/阈值（正式表）。
- `results/eval_remaining/`：env4/LOSO1/day3/P03/LODO3DO 的 TTA。
- `results/eval_lodo/`、`results/eval_common4/`：中间评测。
- `results/uda/`：Tent/SHOT 负结果。
- `results/bootstrap_ci.json`：段级 bootstrap 95% CI。
- `results/onnx/`：OmniCSI ONNX + CPU 延迟。
- `results/p03_output_space_ablation.json`：P03 输出空间消融。
- `results/drift_sweep_joint_common4.json`：合成漂移扫描。
- `results/summary.csv`：聚合表（`python -m omni_csi.collect_results`）。
- `results/majority_baseline.json`：多数类基线。

## 注意

- `results/smoke/test_metrics.json` 是早期失败写出的损坏 JSON，聚合脚本会跳过；可删除。
- 所有精度为段级；切分按 `seg` 分组。
- 单个 split 的测试段较少（LOS 60、3DO 7），方差大；主结果建议 3 seeds。
