# 守望 · Pi 5 性能基准（bench.py 输出）

- 平台：`AMD64` / Windows-11-10.0.26220-SP0
- 线程：4（`OMP_NUM_THREADS`）
- 样本：20 窗（[200,64] 原始幅度）

| 后端 | 模型 | 中位延迟 | p95 | 吞吐 | 峰值 RSS |
|---|---|---:|---:|---:|---:|
| onnx 单模型（+现场头） |  | 19.27 ms | 21.41 ms | 51.2 窗/s | 76 MiB |
| torch 单模型 | single:seednet | 25.18 ms | 26.97 ms | 40.4 窗/s | 544 MiB |
| torch 三模型 Ensemble3 | A_super9,B_p03,C_unified | 37.66 ms | 43.73 ms | 26.7 窗/s | 551 MiB |
## Pi 5 目标评估（估算，未在 Pi 5 实机验证）

> 上表是开发机 x86_64（Windows 11，4 线程）实测，**不是 Pi 5**。
> Pi 5 = Cortex-A76 四核 2.4 GHz；按单核性能约 2–3× 差距折算。

| 指标 | 目标 | onnx 估算 | torch 三模型估算 | 结论 |
|---|---:|---:|---:|---|
| 单窗延迟（中位） | ≤30 ms | 40–60 ms | 90–150 ms | onnx 有风险；torch 不达标 |
| 吞吐（窗/秒，串行） | ≥30 | 17–25 | 7–11 | 均不达标（三模型差距更大） |
| 常驻内存峰值 | <2 GB | 0.1–0.3 GB | 0.6–1.2 GB | 达标 |
| 三模型 votes/probs9 | 要 | 无 votes | 有 | torch 路径满足功能 |

**结论**：内存目标可达；`≤30 ms、≥30 窗/s` 在 Pi 5 上**未证实**——onnx 卡在边缘，
三模型不达标。生产建议：

1. 默认 onnx（实时性优先、无 votes）；需要三模型证据时切 torch，并按 1–2 秒/窗节拍输出
   （串口窗本身就是 2 秒窗，看板不需要 30 窗/s）。
2. 若必须 30 窗/s：在 PC 侧做 int8 量化/裁剪 C 模型后再拷到 Pi，并重跑
   `bench.py` 与精度评估（仓库暂无量化模型，属于后续工作）。
3. 实机验证步骤：`vcgencmd get_throttled` 为 0x0、governor=performance 后运行
   `python bench.py --backend both --windows 50 --threads 4 --json`，把结果贴回本文件。

### 复现命令

```bash
cd /opt/watchman/csi_firmware/tools
/opt/watchman/venv/bin/python bench.py --backend both --windows 50 --threads 4
# 或只测 onnx（无 torch 环境）
/opt/watchman/venv/bin/python bench.py --backend onnx --windows 50 --threads 4
```
