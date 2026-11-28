# OmniCSI：异构标签空间的一个 CSI 模型

> 一句话：一个共享编码器 + 10 类语义本体 + 部分标签训练 + 有界测试时自适应 + 保形阈值，让同一个模型服务 4/6/7/8 类四个 CSI 数据集。

---

## 1. 目录

```
omni_csi/
  ontology.py       10 类本体与数据集 active set
  build_cache.py    四个数据集 → 统一窗口缓存（cache/*.npz）
  data.py           段级切分、类平衡采样、4 通道输入
  model.py          OmniCSI：共享编码器 + 本体头 + 可选域头
  losses.py         部分标签 CE / SupCon / DANN / 原型
  tta.py            有界 TTA（类先验校正 + 原型 + 漂移门）与保形阈值
  train.py          训练入口
  run_eval.py       TTA / 阈值 / 共性 4 类 / 漂移扫描评测
  refresh_ref.py    刷新源域统计、原型、漂移门限
```

## 2. 数据

四个数据集（全部只读，不修改原始数据）：

| 数据集 | 规模 | 标签空间 | 来源 |
|---|---|---|---|
| SW-CSI（自采） | 540 段 → 4,888 窗 | 8 类 | `csi_firmware/tools/raw/p1_*.csv` / `p2_*.csv` |
| ESP-Fi HAR | 2,240 样本 → 17,920 窗 | 7 类 | `refs/espfi_cache.npz` |
| LOS/NLOS | 401 窗 | 6 类 | `refs/losnlos_cache.npz` |
| 3DO | 51 段 → 612 窗 | 4 类 | `csi_firmware/tools/raw/3do_cache_v2.npz` |
| P03（目标房间） | 65 段 → 577 窗 | 4 类（无跌倒） | `csi_firmware/tools/raw/capture/20261119/...` |

构建缓存：

```powershell
cd <repo>
.\.venv-gpu\Scripts\python.exe -m omni_csi.build_cache
```

输出 `omni_csi/cache/{sw,espfi,losnlos,3do,p03}.npz`。每个窗口 200 帧 × 64 子载波；同录制段的窗口用 `seg` 字段分组，评测时不会跨段泄漏。

## 3. 训练

```powershell
# 域内四标签空间（一个模型）
python -m omni_csi.train --mode indomain --datasets sw,espfi,losnlos,3do `
  --epochs 40 --steps 100 --per-ds 24 --width 24 --channels 4 `
  --w-sup 0 --w-dann 0 --dann 0 --out results/indomain_erm

# 留一数据集（LODO）
python -m omni_csi.train --mode lodo --target sw `
  --epochs 25 --steps 100 --per-ds 32 --width 24 --channels 4 `
  --w-sup 0 --w-dann 0 --dann 0 --out results/lodo_sw

# 跨环境（ESP-Fi env4）
python -m omni_csi.train --mode espfi_env --env 4 `
  --epochs 25 --steps 100 --per-ds 48 --width 24 --channels 4 `
  --w-sup 0 --w-dann 0 --dann 0 --out results/espfi_env4

# 跨人（ESP-Fi subject 1）
python -m omni_csi.train --mode espfi_loso --subject 1 --epochs 25 --steps 100 `
  --per-ds 48 --width 24 --channels 4 --w-sup 0 --w-dann 0 --dann 0 `
  --out results/espfi_loso1

# 跨天（3DO day3）
python -m omni_csi.train --mode 3do_day --day 2 --epochs 25 --steps 100 `
  --per-ds 32 --width 24 --channels 4 --w-sup 0 --w-dann 0 --dann 0 `
  --out results/3do_day3

# SW → P03（真实换房间）
python -m omni_csi.train --mode p03 --epochs 25 --steps 100 `
  --per-ds 48 --width 24 --channels 4 --w-sup 0 --w-dann 0 --dann 0 `
  --out results/sw_p03
```

## 4. 评测

```powershell
# 域内测试
python -m omni_csi.run_eval --ckpt results/indomain_erm/ckpt.pt --dataset sw --pool mean

# 共性 4 类 + 有界 TTA
python -m omni_csi.run_eval --ckpt results/lodo_sw/ckpt.pt --dataset sw `
  --common4 --tta bounded --threshold --out results/eval/lodo_sw_common4.json

# 漂移扫描
python -m omni_csi.run_eval --ckpt results/espfi_env4/ckpt.pt --dataset espfi `
  --corrupt gain --level 3 --tta bounded
```

`--tta` 可选：`none / recenter / proto / full / bounded / bounded_recenter / bounded_proto`。
`--pool` 可选：`mean / max / median / center / maxprob`。
`--threshold` 输出固定 τ、监督保形、无监督保形的 coverage/selective accuracy。

## 5. 复现口径

- 所有精度为**段级**：同一段的窗口 logits 聚合后取 argmax。
- 切分按 `seg` 分组，同段窗口不会跨 train/test。
- 随机种子通过 `--seed` 控制；主结果建议 3 seeds。
- 3DO 只用于 4 类任务；共性 4 类（walk/turn/squat/fall）不包含 3DO。
- P03 只作为目标房间，不参与训练。

## 6. 已知问题（诚实清单）

1. **联合训练负迁移**：四数据集 ERM 在 ESP-Fi 上低于单数据集专家（约 50% vs 75%）；这是"一个模型"的真实代价。
2. **TTA 不是万能**：域内/轻漂移下 recenter 可能反噬；漂移门只能降低风险，不能消除。
3. **保形依赖可交换性**：漂移下 coverage 保证是近似的。
4. **3DO/P03 无跌倒类**：不能用于跌倒泛化结论。
5. **ESP-Fi 标签映射**：以 `.mat` 文件夹核对为准（1 run, 2 walk, 3 jump, 4 squat, 5 arm_wave, 6 turn, 7 fall），README 的映射有误。

## 7. 环境

- Python 3.12 / PyTorch 2.14.1+cu126 / RTX 4060 Laptop 8GB
- `<repo>\.venv-gpu\Scripts\python.exe`
- 依赖：numpy, torch, scikit-learn, pandas, scipy, matplotlib
