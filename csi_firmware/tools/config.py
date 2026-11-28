# -*- coding: utf-8 -*-
r"""
config.py —— 守望项目集中配置（唯一真源）

背景：2026-11-15 的代码审计在 `csi_firmware` 里数出 67 处 `F:\newwork` 绝对路径、
24 处 `default="COM12"`，以及散落的阈值（0.88 / 9.15 / 200 帧 / 9 类）。
本模块把这些**核心项**收拢到一处；其余模块 `import config` 使用，不在本地重复写死。

原则
  * 所有值保持与修复前**完全一致**（保留旧值做默认），避免改变行为；
  * 路径可用环境变量覆盖（`WATCHMAN_ROOT` / `WATCHMAN_PORT_RX` / `WATCHMAN_PORT_TX`），
    便于换机器与测试；
  * 只收拢“跨模块共享的常量”；单个脚本内部的局部常量不强制迁移。
"""
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
# 默认根目录 = 仓库根（config.py 位于 csi_firmware/tools/），可用 WATCHMAN_ROOT 覆盖
ROOT = os.environ.get("WATCHMAN_ROOT") or os.path.abspath(os.path.join(_HERE, "..", ".."))
FIRMWARE = os.path.join(ROOT, "csi_firmware")
TOOLS = os.path.join(FIRMWARE, "tools")
RAW = os.path.join(TOOLS, "raw")
REFS = os.path.join(ROOT, "refs")
FIGS = os.path.join(ROOT, "figures")          # 实验图/表输出目录（运行时自动创建）
WATCHMAN = os.path.join(ROOT, "watchman_seed")
PRIVATE = os.path.join(ROOT, "private")

# ---------------- 串口 / 板子 ----------------
PORT_RX = os.environ.get("WATCHMAN_PORT_RX", "COM12")
PORT_TX = os.environ.get("WATCHMAN_PORT_TX", "COM9")
BAUD = 921600
AP_SSID = "CSI_AP"
AP_IP = "192.168.4.1"
TX_HZ = 200

# ---------------- 数据形状 / 采样 ----------------
WIN = 200            # 训练窗口帧数
DECIM = 2            # 200 Hz -> 100 Hz（块平均）
DS = DECIM
N_SUB_NOMINAL = 64   # 标称子载波
N_SUB = 64           # 模型输入子载波（3DO/ESP-Fi 补零到 64）
N_SUB_EFFECTIVE = 52  # 有效子载波
N_CLASS = 9          # 统一类别数（empty/walk/run/turn/jump/wave/squat/fall/sit）
EMB_DIM = 128        # 对比嵌入维度

# ---------------- 门限（与 SSOT 对齐） ----------------
PRESENCE_RATIO = 0.88          # amp_mean / baseline < 0.88 → 有人
AMP_BASELINE_DEFAULT = 9.15    # 空场幅度基线（raw/amp_baseline.json 的实测值）
AMP_BASELINE_JSON = os.path.join(RAW, "amp_baseline.json")
FALL_CLASS_INDEX = 7           # UNIFIED_CN 中"跌倒"的下标
FALL_CONF_MIN = 0.5            # 跌倒告警最低置信度
DRIFT_THRESHOLD = 0.15         # 环境漂移告警阈值
COVERAGE_TARGET = 0.85         # 拒识层目标覆盖率

UNIFIED_CN = ["无人", "行走", "跑步", "转身", "跳跃",
              "挥手", "蹲下", "跌倒", "坐着"]

# ---------------- 模型候选链（产品栈） ----------------
MODEL_CANDIDATES = [
    os.path.join(RAW, "seednet_onsite.pth"),   # 现场一键校准模型（deploy_calibrate.py；存在则置首）
    os.path.join(RAW, "seednet_final.pth"),
    os.path.join(RAW, "riseednet2_final.pth"),
    os.path.join(RAW, "super2wh_final.pth"),
    os.path.join(RAW, "cnn_v3.pth"),
]


def model_path():
    """按候选链返回第一个存在的模型；都不存在时回落到 cnn_v3（保持旧行为）。"""
    for p in MODEL_CANDIDATES:
        if os.path.exists(p):
            return p
    return MODEL_CANDIDATES[-1]
