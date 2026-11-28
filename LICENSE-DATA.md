# 文档、论文与数据许可

代码适用 MIT（见 `LICENSE`）。**文档、论文、图表与自采数据**适用下列条款。

---

## 1. 文档与论文：CC BY 4.0

适用对象：`docs/`、`README.md`、`CONTRIBUTING.md`、`handbook_figs/` 中的文字与图表（论文原文不在本仓库内）。

本作品采用 [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)
许可。你可以复制、分发、修改、商用，但必须：

1. **署名**：注明来源（Watchman Project, Geely University of China）与许可链接；
2. **标注修改**：若改动过内容，需说明改了什么；
3. **不额外限制**：不得用法律条款或技术手段限制他人行使本许可允许的权利。

全文法律文本：<https://creativecommons.org/licenses/by/4.0/legalcode>

---

## 2. 自采数据：尚未发布

- **SW-CSI（540 段 CSI 与配套采集记录）不在本仓库内**。书面知情同意已取得（2026-11），
  机构伦理审查仍在进行；**发布前不分发**，发布后将适用 CC BY 4.0 并附文件级 SHA-256 清单。
- **摄像头/人脸资产不在任何发布范围内**：历史预实验的人脸图像与配对数组已隔离在本地
  `private/`，被 `.gitignore` 排除，任何交付包与公开仓库均不含（见 `docs/DATA_CARD.md` §5）。

## 3. 第三方数据

3DO / ESP-Fi HAR / CSI-Bench / LOS-NLOS / WiFall 等公开数据集**不在本仓库内**，
其下载、使用与再分发受各自原始许可约束；`refs/` 已被 `.gitignore` 排除，不入库、不转售。

## 4. 商标

论文与文档中的第三方商标（ESP32、Wi-Fi、Flutter、PyTorch、ONNX、Raspberry Pi 等）
归各自权利人所有，仅作指称性使用。
