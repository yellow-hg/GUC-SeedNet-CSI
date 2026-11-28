# -*- coding: utf-8 -*-
r"""
temporal_viterbi.py —— 多窗序列判决（HMM / Viterbi）

原则：
  * 转移矩阵**从训练集统计**（P1/P2 540 段真实标签的相邻窗转移），不手写；
  * 观测概率来自每个窗的 9 类概率（ensemble3 的 probs9）；
  * 只做后处理，不是"新模型"。

用法：
  from temporal_viterbi import estimate_transitions, viterbi_decode
  trans = estimate_transitions(label_sequences)      # list[list[int]]
  states = viterbi_decode(probs_seq, trans)          # list[int]
"""
from __future__ import annotations

import numpy as np

CN9 = ["无人", "行走", "跑步", "转身", "跳跃", "挥手", "蹲下", "跌倒", "坐着"]
N = len(CN9)


def estimate_transitions(sequences, n=N, laplace=1e-3, stay_boost=False):
    """由训练段的标签序列统计转移矩阵 A[i,j]=P(j|i)。

    参数
      sequences: list[list[int]]，每个元素是一段视频的逐窗真实类索引
      laplace: 拉普拉斯平滑（避免未见转移为 0）
      stay_boost: 是否额外平滑"保持本类"（默认 False，不手写先验）
    """
    A = np.full((n, n), float(laplace), np.float64)
    for seq in sequences:
        for a, b in zip(seq[:-1], seq[1:]):
            A[int(a), int(b)] += 1.0
    if stay_boost:
        A += np.eye(n) * laplace * 10
    A = A / A.sum(axis=1, keepdims=True)
    return A


def viterbi_decode(probs_seq, trans, prior=None, tie_eps=1e-12):
    """probs_seq: [T, 9] 概率；返回最可能状态序列（int 索引）。"""
    P = np.asarray(probs_seq, np.float64)
    if P.ndim != 2 or P.shape[1] != trans.shape[0]:
        raise ValueError("probs_seq 形状与转移矩阵不匹配")
    T = len(P)
    if T == 0:
        return []
    logA = np.log(np.maximum(trans, 1e-12))
    logP = np.log(np.maximum(P, 1e-12))
    prior = np.full(trans.shape[0], 1.0 / trans.shape[0]) if prior is None else prior
    dp = np.log(prior) + logP[0]
    back = np.zeros((T, trans.shape[0]), np.int32)
    for t in range(1, T):
        cand = dp[:, None] + logA            # [prev, cur]
        back[t] = cand.argmax(axis=0)
        dp = cand.max(axis=0) + logP[t]
    states = [int(dp.argmax())]
    for t in range(T - 1, 0, -1):
        states.append(int(back[t, states[-1]]))
    return states[::-1]


def smooth_probs(probs_seq, trans):
    """把逐窗概率序列解码为状态序列（封装）。"""
    return viterbi_decode(probs_seq, trans)


if __name__ == "__main__":
    # 自检：转移矩阵行归一 + 简单序列
    seqs = [[0, 0, 1, 1, 2], [3, 4, 4, 8, 8]]
    A = estimate_transitions(seqs)
    print("row sums:", A.sum(axis=1).round(6)[:3])
    st = viterbi_decode(np.array([[0.9, 0.05, 0, 0, 0, 0, 0, 0, 0.05],
                                  [0.1, 0.8, 0.05, 0, 0, 0, 0, 0, 0.05],
                                  [0.05, 0.1, 0.8, 0, 0, 0, 0, 0, 0.05]]), A)
    print("states:", [CN9[i] for i in st])

TRANSIENT = {"跌倒", "跳跃", "蹲下", "挥手"}
PERSISTENT = {"无人", "坐着", "行走", "跑步", "转身"}


def majority_filter(states, k=3):
    """滑动多数投票（居中，边缘截断）。"""
    n = len(states)
    out = []
    half = k // 2
    for i in range(n):
        seg = states[max(0, i - half):min(n, i + half + 1)]
        counts = {}
        for c in seg:
            counts[c] = counts.get(c, 0) + 1
        out.append(max(counts, key=counts.get))
    return out


def adaptive_decode(probs_seq, classes=CN9, k_persistent=3):
    """按类别自适应平滑：瞬态类（跌倒/跳跃/蹲下/挥手）走原始 argmax；
    持续类（无人/坐着/行走/跑步/转身）走 k 窗多数平滑；冲突时瞬态优先。"""
    P = np.asarray(probs_seq, np.float64)
    raw = [classes[int(i)] for i in P.argmax(1)]
    smooth = majority_filter(raw, k=k_persistent)
    out = [r if r in TRANSIENT else sm for r, sm in zip(raw, smooth)]
    return out
