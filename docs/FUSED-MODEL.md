# 融合蒸馏模型（fused9）— 方法、四组对比与局限

> ⚠️ 本文档是**开发期实验记录**，其中数字未进入 [`RESULTS.md`](RESULTS.md) 的登记表，**不得对外引用**；对外口径一律以 `RESULTS.md` 为准。

> 版本 2026-11-19；产物：`csi_firmware/tools/raw/fused9.onnx`、`fused9.pth`、
> `raw/fused_eval.json`；脚本：`csi_firmware/tools/distill_fused.py`。

## 1. 方法

- **教师**：`ensemble3`（A_super9 + B_p03 + C_unified）对每个窗口输出 9 类软概率 `p_teacher`。
- **学生**：`seednet_final.pth` 骨干（冻结）+ **新 9 类线性头**（80 维 feat → 9 类）。
- **损失**：`L = 0.5·CE(y, p_student) + 0.5·T²·KL(p_teacher/T ‖ p_student/T)`，`T=3`。
- **划分**：按段分组 5 折（GroupKFold by segment），段互斥断言 5/5 通过；学生只用训练折的教师标签。
- **导出**：`fused9.onnx`（输入 `csi [batch,1,64,200]`，已是 `csibench_norm` 归一化后的张量；
  输出 `act_prob`(5/9 类) + `embed`），ONNX 与 `.pth` 对拍 `act=2.5e-6 / embed=3.8e-7`（≤1e-5）。

## 2. 四组对比（605 段，段级多数票）

| 方法 | 段级 acc | 宏 F1 | 跌倒 precision | 跌倒 recall | 跌倒 FPR |
|---|---|---|---|---|---|
| A 头单独（seednet + super 头，PC） | **88.3%** | **0.879** | 0.936 | 0.967 | 1.65% |
| 三模型投票（ensemble3，PC） | 72.7% | 0.697 | 0.927 | 0.950 | 1.86% |
| **fused9 单模型（蒸馏，OOF）** | **74.5%** | 0.721 | 0.880 | 0.917 | 3.09% |
| 旧 ONNX 单模型（seednet_final.onnx） | 71.2% | 0.634 | 0.716 | 0.883 | 8.66% |

## 3. 判定（按 Lead 规则）

规则：`fused9 段级 acc ≥ 三模型投票 − 1.0 点` → **74.5% ≥ 71.7%，达标（+1.8 点）**。

**但必须如实说明**：fused9 显著低于 **A 头单独（88.3%，−13.7 点）**，也低于
Lead 背景中"骨干 + super 头 93.6%"的实测。原因是教师本身在 P1/P2 上表现弱
（三模型投票仅 72.7%），软标签上限锁死了学生；学生只训了头、未微调骨干，
无法超过教师与 A 头。**因此不建议现在就把 Pi 默认推理切到 fused9**。

## 4. 与 Pi 部署的关系

- `fused9.onnx` 单文件、无 torch、CPU 可跑，满足 Pi（Trixie + py3.11）部署形态；
- 但当前精度低于现有 Pi 路径（`seednet_final.onnx` + super 头 = A 票，88.3%），
  切换会降低产品准确率。**建议保留为可选后端，先用更好的教师（或在 P1/P2 上重训教师）
  再切换**；
- `deploy/raspi/install_pi.sh` 已把 `fused9.onnx` 一并安装到 `csi_firmware/tools/raw/`；
  `watchman-serial.service` 保留原 A 路径，并在注释中给出切换到 fused9 的方法与回退方法
  （需 `onnx_infer` 支持 `--no-head`，当前版本暂无此开关）。

## 5. 局限

- 教师噪声大：ensemble3 在 P1/P2 上仅 72.7%，蒸馏无法超过教师质量上限；
- 学生只训练线性头、骨干冻结；若解冻微调可能提升，但会改变"Pi 无 torch"的导出流程；
- 评估集 605 段与教师训练同源（P1/P2/P03），段级隔离只保证"同段不跨折"，
  不保证"跨位置泛化"——**不得把 74.5% 写成跨位置指标**；
- 跌倒 FPR 3.09% 高于 A 头（1.65%）与投票（1.86%），落地需再校准阈值；
- ONNX 导出使用 dynamo 路径（FFT 算子需要），导出日志中 `onnx.version_converter` 的
  `Pad` 警告不影响已生成模型的数值一致性（已对拍通过）。
