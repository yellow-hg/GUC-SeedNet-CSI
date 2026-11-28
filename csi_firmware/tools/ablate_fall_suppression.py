#!/usr/bin/env python3
"""跌倒抑制规则消融实验

回答模型评审提出的关键问题：
  启用"静止抑制"后，
  (a) 空场/行走的误报下降多少？
  (b) **真人跌倒后保持静止**的真告警，会不会被一起压掉？

协议（严格）：
  - 所有段按段独立处理，窗口互不跨段
  - 抑制规则与线上实现一致：最近 8 个窗口幅度相对波动 < 3% → 跌倒置 0、动作改"坐着"
  - 跌倒判定：fall_p >= 0.50 视为"告警"（含 WATCH 及以上，取最宽口径做保守评估）
输出：raw/fall_suppression_ablation.json
"""
from __future__ import annotations
import glob
import json
import os
import statistics
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, r"F:\newwork\csi_firmware\tools")
sys.path.insert(0, r"F:\newwork\watchman_seed")

from csi_io import load_csi_csv  # noqa: E402
from seed_core import Watchman  # noqa: E402

# ── 显式加载九类现场头（Watchman 默认加载的是 P03 四类头，不含跌倒类）──
_z = np.load(str(Path(r"F:\newwork\csi_firmware\tools\raw\onsite_head_super.npz")), allow_pickle=True)
HEAD_COEF = np.asarray(_z["coef"], np.float32)
HEAD_INTER = np.asarray(_z["intercept"], np.float32)
HEAD_MU = np.asarray(_z["scaler_mean"], np.float32)
HEAD_SD = np.asarray(_z["scaler_scale"], np.float32)
HEAD_CLASSES = [str(c) for c in _z["classes"]]
FALL_IDX = HEAD_CLASSES.index("跌倒") if "跌倒" in HEAD_CLASSES else -1


def head_probs(emb):
    e = (np.asarray(emb, np.float32) - HEAD_MU) / (HEAD_SD + 1e-8)
    logit = HEAD_COEF @ e + HEAD_INTER
    logit = logit - logit.max()
    ex = np.exp(logit)
    return ex / ex.sum()

RAW = Path(r"F:\newwork\csi_firmware\tools\raw")
WIN, STRIDE = 200, 100
FALL_TH = 0.50          # 告警阈值（保守：WATCH 及以上都算告警）
STATIC_REL = 0.03       # 抑制阈值
HIST = 8                # 抑制窗口数

import torch  # noqa: E402


def windows(amp: np.ndarray):
    a = amp[::2]
    out = []
    for i in range(0, max(1, len(a) - WIN), STRIDE):
        w = a[i:i + WIN]
        if len(w) == WIN:
            out.append(w)
    return out


def run_segment(wm, path):
    """返回逐窗口记录 [(amp_mean, fall_p, activity)]。"""
    ts, rssi, amp, ph = load_csi_csv(path)
    ws = windows(amp)
    recs = []
    for w in ws:
        r = wm.predict(w)
        emb = r.get("embedding")
        if emb is None:
            continue
        pr = head_probs(emb)
        recs.append((float(np.mean(w)), float(pr[FALL_IDX]),
                     HEAD_CLASSES[int(np.argmax(pr))]))
    return recs


def apply_suppression(recs):
    """返回启用抑制后的逐窗口 (fall_p_eff, activity_eff)。"""
    out = []
    hist = []
    for (amp_mean, fall_p, act) in recs:
        hist.append(amp_mean)
        if len(hist) > HIST:
            hist.pop(0)
        suppressed = False
        if len(hist) >= 4:
            mu = statistics.mean(hist)
            sd = statistics.pstdev(hist)
            if mu > 1e-6 and (sd / mu) < STATIC_REL:
                suppressed = True
        if suppressed:
            out.append((0.0, "坐着"))
        else:
            out.append((fall_p, act))
    return out


def main():
    print("加载骨干与现场头…", flush=True)
    wm = Watchman(use_ensemble=False)

    groups = {
        "P1_fall": sorted(glob.glob(str(RAW / "p1_fall_*.csv"))),
        "P2_fall": sorted(glob.glob(str(RAW / "p2_fall_*.csv"))),
        "P1_walk": sorted(glob.glob(str(RAW / "p1_walk_*.csv"))),
        "P2_walk": sorted(glob.glob(str(RAW / "p2_walk_*.csv"))),
        "P1_empty": sorted(glob.glob(str(RAW / "p1_empty_*.csv"))),
        "P2_empty": sorted(glob.glob(str(RAW / "p2_empty_*.csv"))),
    }

    res = {}
    for name, files in groups.items():
        if not files:
            print(f"  {name}: 无样本，跳过")
            continue
        n_win = 0
        alarm_off = 0      # 不抑制：告警窗口数
        alarm_on = 0       # 抑制后：告警窗口数
        seg_alarm_off = 0  # 不抑制：段级是否报警（任一窗口）
        seg_alarm_on = 0
        n_seg = 0
        static_tail = 0    # 尾部（最后 3 窗）被判为静止的段数
        for f in files:
            try:
                recs = run_segment(wm, f)
            except Exception as e:  # noqa: BLE001
                print(f"    跳过 {os.path.basename(f)}: {e}")
                continue
            if not recs:
                continue
            n_seg += 1
            sup = apply_suppression(recs)
            n_win += len(recs)
            a_off = sum(1 for (_, p, _) in recs if p >= FALL_TH)
            a_on = sum(1 for (p, _) in sup if p >= FALL_TH)
            alarm_off += a_off
            alarm_on += a_on
            if a_off > 0:
                seg_alarm_off += 1
            if a_on > 0:
                seg_alarm_on += 1
            # 尾部静止判定（跌倒后不动的情形）
            tail = recs[-3:] if len(recs) >= 3 else recs
            amps = [r[0] for r in tail]
            if len(amps) >= 2:
                mu = statistics.mean(amps); sd = statistics.pstdev(amps)
                if mu > 1e-6 and (sd / mu) < STATIC_REL:
                    static_tail += 1
        res[name] = dict(
            n_segments=n_seg, n_windows=n_win,
            alarm_windows_off=alarm_off, alarm_windows_on=alarm_on,
            seg_alarm_off=seg_alarm_off, seg_alarm_on=seg_alarm_on,
            static_tail_segments=static_tail,
            win_alarm_rate_off=round(alarm_off / max(1, n_win), 4),
            win_alarm_rate_on=round(alarm_on / max(1, n_win), 4),
            seg_alarm_rate_off=round(seg_alarm_off / max(1, n_seg), 4),
            seg_alarm_rate_on=round(seg_alarm_on / max(1, n_seg), 4),
        )
        print(f"  {name}: {n_seg} 段 / {n_win} 窗  "
              f"告警率(窗) {res[name]['win_alarm_rate_off']:.3f}→{res[name]['win_alarm_rate_on']:.3f}  "
              f"尾部静止段 {static_tail}", flush=True)

    # 汇总
    fall = [k for k in res if k.endswith("_fall")]
    neg = [k for k in res if not k.endswith("_fall")]
    def agg(keys, field, n_field):
        num = sum(res[k][field] for k in keys)
        den = sum(res[k][n_field] for k in keys)
        return num, den, (num / den if den else None)

    rec_off = agg(fall, "seg_alarm_off", "n_segments")
    rec_on = agg(fall, "seg_alarm_on", "n_segments")
    fp_off = agg(neg, "alarm_windows_off", "n_windows")
    fp_on = agg(neg, "alarm_windows_on", "n_windows")

    summary = {
        "protocol": {
            "window": WIN, "stride": STRIDE, "decimation": "amp[::2]",
            "fall_alarm_threshold": FALL_TH,
            "suppression": f"最近{HIST}窗幅度相对波动 < {STATIC_REL} → 跌倒归零、动作改坐着",
            "segment_level": "任一窗口告警即视为该段报警",
        },
        "fall_recall_segment": {"off": rec_off[2], "on": rec_on[2],
                                "off_ratio": f"{rec_off[0]}/{rec_off[1]}",
                                "on_ratio": f"{rec_on[0]}/{rec_on[1]}"},
        "false_alarm_window": {"off": fp_off[2], "on": fp_on[2],
                               "off_ratio": f"{fp_off[0]}/{fp_off[1]}",
                               "on_ratio": f"{fp_on[0]}/{fp_on[1]}"},
        "per_group": res,
    }
    out = RAW / "fall_suppression_ablation.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== 汇总（段级召回 / 窗级误报）===")
    print(f"  跌倒召回: {rec_off[2]:.3f} → {rec_on[2]:.3f}  ({rec_off[0]}/{rec_off[1]} → {rec_on[0]}/{rec_on[1]})")
    print(f"  非跌倒误报(窗): {fp_off[2]:.4f} → {fp_on[2]:.4f}")
    print(f"\n已写 {out}")


if __name__ == "__main__":
    main()
