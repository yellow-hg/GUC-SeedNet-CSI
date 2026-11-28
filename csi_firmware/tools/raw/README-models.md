# 随仓库提供的模型权重

本目录默认被 `.gitignore` 排除（训练/评测产物不入库），**只放行**下面这些推理必需的小文件。
所有权重均由本仓库代码在本项目自采 + 公开数据上训练，仅用于研究复现。

| 文件 | 大小 | 用途 | 对应文档 |
|---|---|---|---|
| `seednet_final.pth` | ≈1.0 MB | 产品栈主模型（torch），`seed_core` 默认候选 | `docs/MODEL_CARD.md` |
| `seednet_final.onnx` + `.onnx.data` | ≈1.1 MB | 边缘推理（ONNX Runtime，无 torch） | `watchman_seed/pi_infer.py` |
| `fused9.pth` / `fused9.onnx` + `.onnx.data` | ≈1.1 MB | 三模型蒸馏对照（未设为默认） | `docs/FUSED-MODEL.md` |
| `unified_model.pth` / `unified_model.onnx` + `.onnx.data` | ≈1.2 MB | 统一 5 类模型（研究线） | `docs/ACCURACY-UPGRADE.md` |
| `amp_baseline.json` | <1 KB | 空场幅度基线（存在闸门用） | `csi_firmware/tools/config.py` |

## 校验

```bash
sha256sum csi_firmware/tools/raw/*.pth csi_firmware/tools/raw/*.onnx csi_firmware/tools/raw/*.data
```

## 加载

```python
import onnxruntime as ort
sess = ort.InferenceSession("csi_firmware/tools/raw/seednet_final.onnx",
                            providers=["CPUExecutionProvider"])
# 输入 [1, 1, 64, 200]（float32，逐时刻功率归一化后的幅度窗）
outs = sess.run(["act_prob", "embed"], {"csi": x})
```

> 注意：`.onnx` 使用**外部权重**（`.onnx.data`），两者必须放在同一目录。
> 训练中间产物（`*.pth` 的消融版、`*.npz` 缓存、`raw/*.csv` 原始数据）不在仓库内。
