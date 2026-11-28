#!/usr/bin/env python3
"""P2 决定性消融：四种融合规则在同一 605 段上的对照。

规则：
  R1 强制出票（现状）：每模型在自己类别集内 argmax，9 类归一化后等权聚合，≥2 票一致才输出
  R2 真弃权：模型对不支持的类不出票；只统计"支持该段真实类别的模型"的票
  R3 交集投票：只在该段所有成员都支持的类别空间内投票；若无交集则委托给覆盖最广的 A
  R4 分层：粗类（无人/行走/跑步/坐着/跌倒）由全体投票；细类（转身/跳跃/挥手/蹲下）直接委托 A

输出：raw/fusion_rules_ablation.json
"""
from __future__ import annotations
import glob, json, os, sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, r"F:\newwork\csi_firmware\tools")
from ensemble3 import Ensemble3, _windows  # noqa: E402
from csi_io import load_csi_csv  # noqa: E402

RAW = Path(r"F:\newwork\csi_firmware\tools\raw")
CLASS9 = ["无人", "行走", "跑步", "转身", "跳跃", "挥手", "蹲下", "跌倒", "坐着"]
CN2EN = {"无人": "empty", "行走": "walk", "跑步": "run", "转身": "turn", "跳跃": "jump",
         "挥手": "wave", "蹲下": "squat", "跌倒": "fall", "坐着": "sit"}
EN2CN = {v: k for k, v in CN2EN.items()}


def collect():
    """605 段：540 旧 + 65 P03。"""
    items = []
    mapping = {"empty": "无人", "walk": "行走", "run": "跑步", "turn": "转身", "jump": "跳跃",
               "wave": "挥手", "squat": "蹲下", "fall": "跌倒", "stand": "坐着", "sit": "坐着"}
    for f in sorted(glob.glob(str(RAW / "p[12]_*.csv"))):
        base = os.path.basename(f)[:-4].split("_")
        if len(base) != 3 or base[1] not in mapping:
            continue
        items.append(dict(file=f, label=mapping[base[1]], seg=os.path.basename(f)[:-4]))
    for f in sorted(glob.glob(str(RAW / "capture" / "**" / "segment_*.csv"), recursive=True)):
        tag = os.path.basename(f).rsplit("_", 1)[-1].replace(".csv", "")
        if tag in mapping:
            items.append(dict(file=f, label=mapping[tag], seg=os.path.basename(f)[:-4]))
    return items


def seg_predictions(ens, items):
    """返回每条：{A: probs9, B: probs4, C: probs(其集合)} 以及标签。"""
    out = []
    for i, it in enumerate(items):
        try:
            ts, rssi, amp, ph = load_csi_csv(it["file"])
        except Exception:
            continue
        A, B, C = [], [], []
        for w in _windows(amp):
            try:
                r = ens.predict(w)
            except Exception:
                continue
            for v in r.get("votes", []):
                nm = v.get("model", "")
                if "A" in nm or "super" in nm:
                    A.append(r.get("probs9", {}))
                elif "B" in nm or "p03" in nm.lower():
                    B.append(v.get("class"))
                elif "C" in nm or "unified" in nm.lower():
                    C.append(v.get("class"))
        if not A:
            continue
        p9 = {c: float(np.mean([d.get(c, 0.0) for d in A])) for c in CLASS9}
        s = sum(p9.values()) or 1.0
        p9 = {c: v / s for c, v in p9.items()}
        out.append(dict(seg=it["seg"], label=it["label"],
                        A=p9,
                        B=Counter(B).most_common(1)[0][0] if B else None,
                        C=Counter(C).most_common(1)[0][0] if C else None))
        if (i + 1) % 50 == 0:
            print(f"    {i+1}/{len(items)}", flush=True)
    return out


# 各成员支持的类别（来自 ensemble3 的实际类别清单）
SUP = {
    "A": set(CLASS9),
    "B": {"无人", "行走", "跑步", "坐着"},
    "C": {"无人", "行走", "跑步", "坐着", "跌倒"},
}
COARSE = {"无人", "行走", "跑步", "坐着", "跌倒"}
FINE = {"转身", "跳跃", "挥手", "蹲下"}


def r1_forced(rec):
    """现状：三票等权，各票在自己集合内取最大，≥2 一致才输出，否则取 A。"""
    votes = [rec["A"] and max(rec["A"], key=rec["A"].get),
             rec["B"], rec["C"]]
    votes = [v for v in votes if v]
    if not votes:
        return max(rec["A"], key=rec["A"].get)
    c = Counter(votes)
    top, n = c.most_common(1)[0]
    return top if n >= 2 else max(rec["A"], key=rec["A"].get)


def r2_abstain(rec):
    """真弃权：不支持该段真实类别的模型不出票（用真值做上界诊断）。"""
    truth = rec["label"]
    votes = []
    if truth in SUP["A"]:
        votes.append(max(rec["A"], key=rec["A"].get))
    if rec["B"] and truth in SUP["B"]:
        votes.append(rec["B"])
    if rec["C"] and truth in SUP["C"]:
        votes.append(rec["C"])
    if not votes:
        return max(rec["A"], key=rec["A"].get)
    c = Counter(votes)
    return c.most_common(1)[0][0]


def r3_intersection(rec):
    """交集投票：B、C 不可表示的类上直接委托 A。"""
    votes = []
    for m in ("B", "C"):
        if rec[m]:
            votes.append(rec[m])
    votes.append(max(rec["A"], key=rec["A"].get))
    c = Counter(votes)
    top, n = c.most_common(1)[0]
    return top if n >= 2 else max(rec["A"], key=rec["A"].get)


def r4_hierarchical(rec):
    """分层：粗类全体投票；细类委托 A。"""
    a_top = max(rec["A"], key=rec["A"].get)
    if a_top in FINE:
        return a_top
    votes = [a_top] + [rec[m] for m in ("B", "C") if rec[m]]
    c = Counter(votes)
    top, n = c.most_common(1)[0]
    return top if n >= 2 else a_top



def r1b_uncertain(rec):
    """真实系统行为：三票等权，<2 一致则输出"不确定"（记为错）。"""
    votes = [max(rec["A"], key=rec["A"].get) if rec["A"] else None,
             rec["B"], rec["C"]]
    votes = [v for v in votes if v]
    if not votes:
        return "不确定"
    c = Counter(votes)
    top, n = c.most_common(1)[0]
    return top if n >= 2 else "不确定"

RULES = {"R1_forced_fallback": r1_forced,
         "R1b_forced_uncertain": r1b_uncertain, "R2_abstain": r2_abstain,
         "R3_intersection": r3_intersection, "R4_hierarchical": r4_hierarchical,
         "R0_A_only": lambda r: max(r["A"], key=r["A"].get)}


def main():
    print("载入 605 段…", flush=True)
    items = collect()
    print(f"  {len(items)} 段", flush=True)
    ens = Ensemble3(verbose=False)
    print("  模型已载入", flush=True)
    recs = seg_predictions(ens, items)
    print(f"  有效 {len(recs)} 段", flush=True)

    res = {"n_segments": len(recs), "rules": {}}
    for name, fn in RULES.items():
        pred = [fn(r) for r in recs]
        truth = [r["label"] for r in recs]
        acc = float(np.mean([p == t for p, t in zip(pred, truth)]))
        # 宏 F1
        f1s = []
        for c in CLASS9:
            tp = sum(1 for p, t in zip(pred, truth) if p == c and t == c)
            fp = sum(1 for p, t in zip(pred, truth) if p == c and t != c)
            fn_ = sum(1 for p, t in zip(pred, truth) if p != c and t == c)
            if tp + fn_ == 0:
                continue
            pr = tp / (tp + fp) if tp + fp else 0
            rc = tp / (tp + fn_) if tp + fn_ else 0
            f1s.append(2 * pr * rc / (pr + rc) if pr + rc else 0)
        macro_f1 = float(np.mean(f1s)) if f1s else 0.0
        # 跌倒误报率
        nonfall = [(p, t) for p, t in zip(pred, truth) if t != "跌倒"]
        fpr = float(np.mean([p == "跌倒" for p, t in nonfall])) if nonfall else 0.0
        res["rules"][name] = {"acc": round(acc, 4), "macro_f1": round(macro_f1, 4),
                              "fall_fpr": round(fpr, 4)}
        print(f"  {name:<16} acc={acc*100:5.2f}%  macroF1={macro_f1:.3f}  fallFPR={fpr*100:5.2f}%")

    (RAW / "fusion_rules_ablation.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n已写 raw/fusion_rules_ablation.json")


if __name__ == "__main__":
    main()
