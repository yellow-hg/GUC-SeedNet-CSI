# -*- coding: utf-8 -*-
r"""
adaptive_fsm_eval.py —— ① 自适应时序平滑 ② 跌倒 FSM 实测

① 三组对比（同一批 114 段：P03 全部 + 旧 P1/P2 每类 6 段）：
   基线（单窗 argmax）/ 固定 3 窗多数 / 自适应（瞬态类 1 窗、持续类 3 窗）
   报总段级 + 逐类（重点 跳跃/蹲下）。

② 跌倒 FSM：
   正样本：旧 P1 fall 全部 60 段；负样本：旧非跌倒 420 段 + P03 66 段。
   对比：单窗阈值 0.5 vs 状态机；指标 FPR / Recall / 平均确认延迟（秒）。

输出：raw/adaptive_smooth_eval.json、raw/fall_fsm_eval.json
"""
import glob
import json
import os
import sys
import time
from collections import Counter, defaultdict

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np  # noqa: E402

import ensemble3 as E3  # noqa: E402
from temporal_viterbi import majority_filter, adaptive_decode, TRANSIENT  # noqa: E402
from fall_fsm import FallFSM  # noqa: E402

CN9 = E3.CN9
RAW = os.path.join(HERE, "raw")
P03_ROOT = os.path.join(RAW, "capture", "20261119")
OUT_A = os.path.join(RAW, "adaptive_smooth_eval.json")
OUT_B = os.path.join(RAW, "fall_fsm_eval.json")


def prep(files, stride=100):
    from csi_io import load_csi_csv
    segs = []
    for f in files:
        lab = E3._label_cn_from_name(f)
        _ts, _r, amp, _p = load_csi_csv(f)
        a = np.asarray(amp, np.float32)[::2]
        n = (len(a) - 200) // stride + 1 if len(a) >= 200 else 0
        if n <= 0:
            continue
        segs.append({"file": f, "label": lab, "amp": a, "n": n, "stride": stride})
    return segs


def run_windows(ens, segs):
    for s in segs:
        probs, tops = [], []
        for k in range(s["n"]):
            i0 = k * s["stride"]
            r = ens.predict(s["amp"][i0:i0 + 200])
            p = [float(r["probs9"].get(c, 0.0)) for c in CN9]
            probs.append(p)
            tops.append(CN9[int(np.argmax(p))])
        s["probs"] = probs
        s["raw"] = tops
    return segs


def evaluate(segs, method):
    per_class = defaultdict(lambda: [0, 0])       # 段级 [hit, total]
    win_class = defaultdict(lambda: [0, 0])       # 窗级
    for s in segs:
        if method == "baseline":
            pred = s["raw"]
        elif method == "fixed3":
            pred = majority_filter(s["raw"], 3)
        else:
            pred = adaptive_decode(s["probs"], CN9, k_persistent=3)
        seg_pred = Counter(pred).most_common(1)[0][0]
        per_class[s["label"]][1] += 1
        per_class[s["label"]][0] += int(seg_pred == s["label"])
        for t, p in zip(s["raw"], pred):
            win_class[s["label"]][1] += 1
            win_class[s["label"]][0] += int(p == s["label"])
    n_seg = sum(v[1] for v in per_class.values())
    n_hit = sum(v[0] for v in per_class.values())
    n_win = sum(v[1] for v in win_class.values())
    n_whit = sum(v[0] for v in win_class.values())
    return {"segment_acc": n_hit / max(n_seg, 1),
            "window_acc": n_whit / max(n_win, 1),
            "per_class_segment": {k: v[0] / max(v[1], 1) for k, v in per_class.items()},
            "per_class_window": {k: v[0] / max(v[1], 1) for k, v in win_class.items()},
            "n_segments": n_seg, "n_windows": n_win}


def main():
    t0 = time.time()
    ens = E3.Ensemble3(verbose=False)
    print(f"[ens3] 模型 {[t for t, *_ in ens.models]} C={'加载' if ens.c_model else '未加载'}")

    # ---------------- ① 自适应平滑 ----------------
    p03 = sorted(glob.glob(os.path.join(P03_ROOT, "**", "segment_*.csv"),
                           recursive=True))
    old = E3.old_sample_files(6)
    segs = prep(p03 + old, stride=100)
    print(f"[①] 数据：{len(segs)} 段（P03 {len(p03)} + 旧 {len(old)}），"
          f"窗口 stride=100")
    run_windows(ens, segs)
    res = {"baseline": evaluate(segs, "baseline"),
           "fixed3": evaluate(segs, "fixed3"),
           "adaptive": evaluate(segs, "adaptive"),
           "protocol": {"n_segments": len(segs), "stride": 100,
                        "transient": sorted(TRANSIENT),
                        "persistent_window": 3,
                        "note": "P03 66 段中 65 段有效 + 旧 P1/P2 每类 6 段"}}
    print("\n[①] 结果")
    for m in ("baseline", "fixed3", "adaptive"):
        r = res[m]
        print(f"  {m:<9} 段级 {r['segment_acc']*100:5.1f}%  窗级 {r['window_acc']*100:5.1f}%")
    for cls in ("跳跃", "蹲下", "转身", "跑步", "挥手"):
        b = res["baseline"]["per_class_segment"].get(cls)
        f = res["fixed3"]["per_class_segment"].get(cls)
        a = res["adaptive"]["per_class_segment"].get(cls)
        if a is not None:
            print(f"    {cls}: 基线 {b*100:5.1f}%  固定3 {f*100:5.1f}%  自适应 {a*100:5.1f}%")
    json.dump(res, open(OUT_A, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("写入", OUT_A)

    # ---------------- ② 跌倒 FSM ----------------
    p1_fall = sorted(glob.glob(os.path.join(RAW, "p1_fall_*.csv")))
    p1_non = [f for f in sorted(glob.glob(os.path.join(RAW, "p1_*.csv")))
              if "_fall_" not in os.path.basename(f)]
    p2_non = [f for f in sorted(glob.glob(os.path.join(RAW, "p2_*.csv")))
              if "_fall_" not in os.path.basename(f)]
    pos_files = p1_fall
    neg_files = p1_non + p2_non + p03
    print(f"\n[②] 跌倒：正样本 {len(pos_files)} 段；负样本 {len(neg_files)} 段")
    pos = prep(pos_files, stride=200)
    neg = prep(neg_files, stride=200)
    run_windows(ens, pos)
    run_windows(ens, neg)
    hop_s = 200 / 100.0                  # 窗移 200 帧 @100Hz = 2 s

    def baseline_metrics(segs):
        alarms, delays = [], []
        for s in segs:
            idx = [k for k, p in enumerate(s["probs"])
                   if p[CN9.index("跌倒")] >= 0.5]
            alarms.append(bool(idx))
            delays.append(idx[0] * hop_s if idx else None)
        return alarms, delays

    def fsm_metrics(segs, **kw):
        fsm = FallFSM(**kw)
        out = []
        for s in segs:
            wins = []
            for k, p in enumerate(s["probs"]):
                i0 = k * 200
                wins.append({
                    "probs9": dict(zip(CN9, p)),
                    "amp_mean": float(np.mean(s["amp"][i0:i0 + 200])),
                    "presence": True,
                })
            out.append(fsm.run(wins))
        return out

    def report(alarm, delay, n_pos, n_neg):
        tp = sum(1 for i in range(n_pos) if alarm[i])
        fp = sum(1 for i in range(n_pos, n_pos + n_neg) if alarm[i])
        det = [delay[i] for i in range(n_pos) if alarm[i] and delay[i] is not None]
        return {"recall": tp / max(n_pos, 1), "n_detected": tp, "n_pos": n_pos,
                "false_positive_rate": fp / max(n_neg, 1), "n_fp": fp,
                "n_neg": n_neg, "mean_delay_s": float(np.mean(det)) if det else None}

    b_alarm, b_delay = baseline_metrics(pos + neg)
    b = report(b_alarm, b_delay, len(pos), len(neg))
    f_out = fsm_metrics(pos + neg)
    f_alarm = [r["confirmed"] for r in f_out]
    f_delay = [(r["delay_windows"] * hop_s if r["confirmed"]
                and r["delay_windows"] is not None else None) for r in f_out]
    f = report(f_alarm, f_delay, len(pos), len(neg))
    res_b = {"protocol": {"positive": "旧 P1 fall 60 段", "negative":
                          f"旧 P1/P2 非跌倒 {len(p1_non)+len(p2_non)} 段 + P03 {len(p03)} 段",
                          "stride": 200, "hop_s": hop_s,
                          "fsm": "候选≥2窗 p_fall≥0.5；3 窗内幅度降15%或低活动确认；恢复则降级"},
             "single_window": b, "fsm": f,
             "fsm_rule": {"amp_drop": 0.15, "candidate_windows": 2,
                          "confirm_window": 3}}
    print(f"  单窗阈值: Recall {b['recall']*100:.1f}%  FPR {b['false_positive_rate']*100:.1f}%"
          f"  延迟 {b['mean_delay_s']}")
    print(f"  FSM     : Recall {f['recall']*100:.1f}%  FPR {f['false_positive_rate']*100:.1f}%"
          f"  延迟 {f['mean_delay_s']}")
    json.dump(res_b, open(OUT_B, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("写入", OUT_B)
    print(f"用时 {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
