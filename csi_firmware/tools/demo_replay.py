#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""demo_replay.py —— 无硬件演示驱动

用途：板子掉线时，用已采集的 66 段数据持续"喂"给看板，让 /api/state 保持变化。
原理：直接写 watchman_seed/data/live_state.json（看板读这个文件），
      按窗（200 帧）滚动预测，1 Hz 更新一次，循环播放。

用法：
  python demo_replay.py                 # 循环播放全部 66 段
  python demo_replay.py --class sit     # 只播某一类
  python demo_replay.py --once          # 播一轮就退出
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parents[1]
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(ROOT / "watchman_seed"))

os.environ.setdefault("SEED_DEVICE", "cpu")

from csi_io import load_csi_csv          # noqa: E402
from seed_core import Watchman           # noqa: E402

STATE = ROOT / "watchman_seed" / "data" / "live_state.json"
CAPTURE = TOOLS / "raw" / "capture"


def discover(only: str | None) -> list[tuple[str, Path]]:
    out = []
    for f in sorted(glob.glob(str(CAPTURE / "**" / "segment_*.csv"), recursive=True)):
        lab = os.path.basename(f).rsplit("_", 1)[-1].replace(".csv", "")
        if only and lab != only:
            continue
        out.append((lab, Path(f)))
    return out


def write_state(payload: dict) -> None:
    tmp = STATE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    for _ in range(3):
        try:
            os.replace(tmp, STATE)
            return
        except PermissionError:
            time.sleep(0.05)
    # 极端情况下退化为直接覆盖
    STATE.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--class", dest="cls", default=None)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--interval", type=float, default=1.0)
    args = ap.parse_args()

    segs = discover(args.cls)
    if not segs:
        print("[demo] 没找到数据段")
        return 1
    print(f"[demo] 载入 {len(segs)} 段，模型加载中…")
    wm = Watchman()
    print(f"[demo] head={getattr(wm,'head','?')} baseline={float(wm.baseline_amp):.3f} 开始播放")

    total = 0
    while True:
        for lab, path in segs:
            ts, rssi, amp, ph = load_csi_csv(path)
            a = amp[::2]                       # 200→100 Hz
            preds, confs = [], []
            for i in range(0, max(1, len(a) - 200), 100):
                w = a[i:i + 200]
                if len(w) < 200:
                    break
                r = wm.predict(w)
                preds.append(r.get("activity"))
                confs.append(float(r.get("conf") or 0))
                total += 1
                write_state({
                    "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "presence": r.get("presence"),
                    "final_activity": r.get("activity"),
                    "conf": r.get("conf"),
                    "abstain": r.get("abstain"),
                    "fall_state": "NONE",
                    "drift": r.get("drift", 0.0),
                    "route": "demo_replay",
                    "amp_mean": r.get("amp_mean"),
                    "ratio": r.get("ratio"),
                    "agreement": True,
                    "cross_activity": r.get("activity"),
                    "cross_conf": r.get("conf"),
                    "agreement": r.get("agreement"),
                    "votes": r.get("votes"),
                    "probs9": r.get("probs9"),
                    "demo": {"segment": path.name, "truth": lab,
                             "win": i // 100 + 1,
                             "pred_top": Counter(preds).most_common(1)[0][0] if preds else None,
                             "mean_conf": round(float(np.mean(confs)), 4) if confs else None},
                })
                time.sleep(args.interval / max(1, len(range(0, max(1, len(a) - 200), 100))))
            acc = np.mean([1 if p == lab else 0 for p in preds]) if preds else 0.0
            print(f"  [{lab:<6}] {path.name:<28} 窗={len(preds):>2} "
                  f"预测={dict(Counter(preds).most_common(2))} 本段命中率={acc:.0%}")
        print(f"[demo] 一轮结束，累计 {total} 窗；{'退出' if args.once else '循环重播'}")
        if args.once:
            return 0


if __name__ == "__main__":
    sys.exit(main())
