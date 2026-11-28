#!/usr/bin/env python3
"""伪连续流事件级评估（修正版）：按段记账，跌倒段内告警算命中，非跌倒段内算误报。"""
from __future__ import annotations
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

RAW = Path(r"F:\newwork\csi_firmware\tools\raw")
SEG_SECONDS = 10.0
REPEATS = 500
WATCH_TH, CONF_TH = 0.50, 0.80
WATCH_PERSIST, CONF_PERSIST = 5, 3
ALARM_WINDOW = 15          # 允许命中判定的窗口数（含段尾之后 5 窗）


def state_stream(p):
    out, w_run, c_run = [], 0, 0
    for v in p:
        w_run = w_run + 1 if v >= WATCH_TH else 0
        c_run = c_run + 1 if v >= CONF_TH else 0
        out.append("CONFIRMED" if c_run >= CONF_PERSIST else ("WATCH" if w_run >= WATCH_PERSIST else "NONE"))
    return out


def main():
    z = np.load(str(RAW / "_paper_emb_cache.npz"), allow_pickle=True)
    emb, y, seg = z["emb"], z["y"], z["seg"]
    dom = np.array([s.split("|")[0] for s in seg])
    tr = np.isin(dom, ["P1", "P2"])
    mu, sd = emb[tr].mean(0), emb[tr].std(0) + 1e-8
    clf = LogisticRegression(max_iter=2000, C=1.0).fit((emb[tr] - mu) / sd, y[tr])
    cls = list(clf.classes_)
    fi = cls.index("跌倒")
    p_all = clf.predict_proba((emb - mu) / sd)[:, fi]

    by = defaultdict(list)
    for i, s in enumerate(seg):
        by[s].append(i)
    segs = [dict(label=str(y[ix[0]]), p=p_all[ix]) for s, ix in by.items() if len(ix) >= WATCH_PERSIST]
    falls = [s for s in segs if s["label"] == "跌倒"]
    nons = [s for s in segs if s["label"] != "跌倒"]
    print(f"段 {len(segs)}（跌倒 {len(falls)}，非跌倒 {len(nons)}）")

    rng = np.random.RandomState(0)
    hit, lat, fire = [], [], []
    for _ in range(REPEATS):
        picks = list(rng.choice(len(nons), 9))
        include_fall = len(falls) > 0
        if include_fall:
            picks.append(len(nons) + int(rng.choice(len(falls))))
        rng.shuffle(picks)
        stream, owner = [], []
        for pi in picks:
            s = nons[pi] if pi < len(nons) else falls[pi - len(nons)]
            stream.extend(s["p"]); owner.extend([pi >= len(nons)] * len(s["p"]))
        p = np.array(stream); owner = np.array(owner)
        st = state_stream(p)
        conf = np.array([v == "CONFIRMED" for v in st])

        if include_fall:
            # 任务：流中唯一一个跌倒段是否被命中
            fidx = [i for i, o in enumerate(owner) if o]
            start = fidx[0]
            # 命中窗口 = 跌倒段起点起 ALARM_WINDOW 个窗口内任意 CONFIRMED
            seg_len = len(fidx)
            window = conf[start:min(len(conf), start + seg_len + 5)]
            hit.append(1.0 if window.any() else 0.0)
            if window.any():
                lat.append(int(np.argmax(window)))
        # 误报：非跌倒窗上的 CONFIRMED 次数
        n_fa = int(conf[~owner].sum())
        hours = float((~owner).sum()) / 3600.0
        fire.append(n_fa / max(hours, 1e-9))

    hit = np.array(hit); lat = np.array(lat) if lat else np.array([0]); fire = np.array(fire)

    def ci(a, fn=np.mean):
        bs = [fn(rng.choice(a, len(a), replace=True)) for _ in range(2000)]
        return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

    res = {"note": "synthetic continuous stream (10 segments concatenated); not a real recording",
           "n_segments": len(segs), "n_fall": len(falls), "repeats": REPEATS,
           "segment_seconds": SEG_SECONDS,
           "thresholds": {"watch": WATCH_TH, "confirmed": CONF_TH,
                          "watch_persist": WATCH_PERSIST, "confirm_persist": CONF_PERSIST},
           "event_recall": {"mean": float(hit.mean()), "ci95": ci(hit)},
           "alarm_latency_windows": {"median": float(np.median(lat)), "mean": float(lat.mean()),
                                     "ci95_mean": ci(lat)},
           "false_alarms_per_hour": {"median": float(np.median(fire)),
                                     "ci95_median": ci(fire, np.median),
                                     "mean": float(fire.mean())}}
    (RAW / "event_level_stream.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"事件级召回 : {hit.mean()*100:.1f}%  95%CI [{res['event_recall']['ci95'][0]*100:.1f}, "
          f"{res['event_recall']['ci95'][1]*100:.1f}]  (n={len(hit)})")
    print(f"告警延迟   : 中位 {np.median(lat):.0f} 窗(≈秒)  均值 {lat.mean():.1f}")
    print(f"每小时误报 : 中位 {np.median(fire):.1f}  95%CI [{res['false_alarms_per_hour']['ci95_median'][0]:.1f}, "
          f"{res['false_alarms_per_hour']['ci95_median'][1]:.1f}]")
    print(f"\n已写 {RAW/'event_level_stream.json'}")


if __name__ == "__main__":
    main()
