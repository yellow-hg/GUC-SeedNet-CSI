# -*- coding: utf-8 -*-
"""统一语义本体与数据集规格。

设计要点
--------
四个语料的类别集合互不相同（4/6/7/8 类），但都是同一个 10 类动作本体的子集。
本模块只定义本体与每个数据集的“可用输出集合”，不定义任何模型结构。
"""

from __future__ import annotations

# 统一动作本体。顺序一旦发布不得改动；新类只能追加。
CLASSES = [
    "empty", "walk", "run", "turn", "jump",
    "wave", "squat", "fall", "sit", "lie",
]
CLASSES_CN = [
    "无人", "行走", "跑步", "转身", "跳跃",
    "挥手", "蹲下", "跌倒", "坐着", "躺下",
]
C2I = {c: i for i, c in enumerate(CLASSES)}
N_CLASS = len(CLASSES)

# 数据集 id
DATASETS = {
    "sw": {
        "id": 0,
        "name": "SW-CSI（自采）",
        "classes": ["empty", "walk", "run", "turn", "jump", "wave", "squat", "fall"],
        "k_real": 64,
        "hz": 100,
    },
    "espfi": {
        "id": 1,
        "name": "ESP-Fi HAR",
        "classes": ["run", "walk", "jump", "squat", "wave", "turn", "fall"],
        "k_real": 52,
        "hz": 100,
    },
    "losnlos": {
        "id": 2,
        "name": "LOS/NLOS",
        "classes": ["sit", "fall", "lie", "walk", "turn", "squat"],
        "k_real": 30,
        "hz": 100,
    },
    "3do": {
        "id": 3,
        "name": "3-Days Office",
        "classes": ["empty", "walk", "sit", "lie"],
        "k_real": 52,
        "hz": 100,
    },
    "p03": {
        "id": 4,
        "name": "P03（自采第二房间）",
        "classes": ["empty", "walk", "run", "sit"],
        "k_real": 64,
        "hz": 100,
    },
}

ID2DATASET = {v["id"]: k for k, v in DATASETS.items()}

# 三个含动态动作的语料的共性 4 类（3DO 没有 turn/squat/fall，故不参与）
COMMON4 = ["walk", "turn", "squat", "fall"]
COMMON4_IDX = [C2I[c] for c in COMMON4]


def active_mask(dataset: str) -> list[bool]:
    """返回长度 N_CLASS 的布尔掩码：该数据集在推理时允许输出的类。"""
    active = set(DATASETS[dataset]["classes"])
    return [c in active for c in CLASSES]


def active_idx(dataset: str) -> list[int]:
    return [i for i, ok in enumerate(active_mask(dataset)) if ok]


def label_subset(dataset: str, names: list[str]) -> list[int]:
    """把数据集标签名映射到本体索引。"""
    return [C2I[n] for n in names]
