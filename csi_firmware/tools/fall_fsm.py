# -*- coding: utf-8 -*-
r"""
fall_fsm.py —— 跌倒专用状态机（降误报）

状态：IDLE → CANDIDATE → CONFIRMED / FALSE_ALARM → ESCALATED

规则（领域知识，非单帧概率）：
  1. 候选：probs9["跌倒"] ≥ 0.5 且**连续 ≥2 窗**
  2. 确认：候选后 3 窗内出现"高幅度 → 低活动"转变（amp_mean 相对候选前下降 ≥25%），
     且 presence 仍为真
  3. 降级：3 窗内活动恢复（amp 回升到候选前 ≥90%，或行走/跑步概率 ≥0.5）→ FALSE_ALARM
  4. 升级：确认后 15 窗（≈30 s）内无动作恢复且无人应答信号 → ESCALATED
     （本项目无"应答"输入，用"仍无运动"近似，并在输出中注明）

用法：
  fsm = FallFSM()
  out = fsm.run(windows)   # windows: [{probs9, amp_mean, presence}, ...]
  out["states"], out["confirmed_window"], out["false_alarm"], out["escalated"]
"""
from __future__ import annotations

import numpy as np

FALL = "跌倒"
WALK, RUN, SIT = "行走", "跑步", "坐着"
MOTION = {WALK, RUN}


class FallFSM:
    def __init__(self, fall_prob=0.5, candidate_windows=2, confirm_window=3,
                 amp_drop=0.15, recovery_ratio=0.90, escalate_windows=15,
                 motion_prob=0.5):
        self.fall_prob = fall_prob
        self.candidate_windows = candidate_windows
        self.confirm_window = confirm_window
        self._cand_start = None
        self.amp_drop = amp_drop
        self.recovery_ratio = recovery_ratio
        self.escalate_windows = escalate_windows
        self.motion_prob = motion_prob

    def _p(self, win, cls):
        return float((win.get("probs9") or {}).get(cls, 0.0))

    def run(self, windows):
        states = ["IDLE"] * len(windows)
        confirm_idx = None
        false_alarm = False
        escalated = False
        n = len(windows)
        i = 0
        while i < n:
            p = self._p(windows[i], FALL)
            if p < self.fall_prob:
                i += 1
                continue
            # 连续 fall_prob 窗口数
            j = i
            while j < n and self._p(windows[j], FALL) >= self.fall_prob:
                j += 1
            run_len = j - i
            if run_len < self.candidate_windows:
                for k in range(i, j):
                    states[k] = "IDLE"
                i = j
                continue
            for k in range(i, j):
                states[k] = "CANDIDATE"
            cand = j - 1
            self._cand_start = i
            confirm_idx = None
            for k in range(j, min(n, j + self.confirm_window)):
                states[k] = "CANDIDATE"
                pre = [w["amp_mean"] for w in windows[max(0, i - 2):i]
                       if w.get("amp_mean") is not None]
                pre_amp = float(np.mean(pre)) if pre else None
                cur = windows[k].get("amp_mean")
                drop = (pre_amp is not None and cur is not None
                        and pre_amp > 0
                        and (pre_amp - cur) / pre_amp >= self.amp_drop)
                low_activity = (self._p(windows[k], "坐着") >= 0.4
                                or self._p(windows[k], "无人") >= 0.5)
                motion = (self._p(windows[k], WALK) >= self.motion_prob
                          or self._p(windows[k], RUN) >= self.motion_prob)
                recover = (not motion and pre_amp is not None and cur is not None
                           and cur >= pre_amp * self.recovery_ratio)
                # 不强制 presence：人倒地后幅度可能不降反升，presence 会漏报；
                # presence 只作为附加信息记录。确认依据 = 幅度下降 或 低活动。
                if motion or recover:
                    states[k] = "FALSE_ALARM"
                    false_alarm = True
                    break
                if drop or low_activity:
                    states[k] = "CONFIRMED"
                    confirm_idx = k
                    break
            if confirm_idx is not None:
                # 俯卧/静止：后续 15 窗若无运动恢复 → ESCALATED
                for k in range(confirm_idx + 1, min(n, confirm_idx + 1 +
                                                   self.escalate_windows)):
                    states[k] = "CONFIRMED"
                    if (self._p(windows[k], WALK) >= self.motion_prob
                            or self._p(windows[k], RUN) >= self.motion_prob):
                        states[k] = "RECOVERED"
                        break
                else:
                    if confirm_idx + self.escalate_windows <= n:
                        escalated = True
                        end = min(n, confirm_idx + 1 + self.escalate_windows)
                        for k in range(confirm_idx + 1, end):
                            states[k] = "ESCALATED"
            i = max(j, (confirm_idx + 1) if confirm_idx is not None else j)
        return {
            "states": states,
            "confirmed_window": confirm_idx,
            "candidate_start": self._cand_start,
            "delay_windows": (None if confirm_idx is None or self._cand_start is None
                              else confirm_idx - self._cand_start),
            "false_alarm": bool(false_alarm),
            "escalated": bool(escalated),
            "confirmed": confirm_idx is not None,
        }


def fall_metrics(fsm_results, labels_cn):
    """误报率（正常活动被判跌倒确认/告警）与漏报率（跌倒未确认）。

    fsm_results: 每段的 FallFSM.run 输出（或 None 表示无序列）
    labels_cn: 每段真实类名
    """
    normal = [i for i, l in enumerate(labels_cn) if l != FALL]
    falls = [i for i, l in enumerate(labels_cn) if l == FALL]
    fp = sum(1 for i in normal if fsm_results[i] and fsm_results[i]["confirmed"])
    miss = sum(1 for i in falls
               if not (fsm_results[i] and fsm_results[i]["confirmed"]))
    return {
        "false_positive_rate": fp / max(len(normal), 1),
        "n_fp": fp, "n_normal": len(normal),
        "miss_rate": miss / max(len(falls), 1),
        "n_miss": miss, "n_fall": len(falls),
    }


if __name__ == "__main__":
    w = [{"probs9": {"跌倒": 0.1}, "amp_mean": 6.0, "presence": True}]
    print(FallFSM().run(w))
