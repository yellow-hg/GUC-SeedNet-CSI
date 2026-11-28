#!/usr/bin/env python3
"""验证「双高度符号翻转」：同一批人、只改板高，人体引起的幅度变化方向相反。
   这是项目文档里记载但从未被本会话复算过的一个物理现象。"""
import glob, os, sys
from collections import defaultdict
import numpy as np

sys.path.insert(0, r"F:\newwork\csi_firmware\tools")
from csi_io import load_csi_csv  # noqa: E402

RAW = r"F:\newwork\csi_firmware\tools\raw"
res = defaultdict(dict)

for pos in ("p1", "p2"):
    for tag in ("empty", "walk", "fall", "sit"):
        files = sorted(glob.glob(os.path.join(RAW, f"{pos}_{tag}_*.csv")))
        if not files:
            continue
        vals = []
        for f in files[:20]:
            try:
                ts, rssi, amp, ph = load_csi_csv(f)
            except Exception:
                continue
            if amp is None or len(amp) == 0:
                continue
            vals.append(float(np.mean(amp[:, :52])))
        if vals:
            res[pos][tag] = (float(np.mean(vals)), len(vals))

print(f"{'位置':<4}{'类别':<8}{'平均幅度':>10}{'段数':>6}")
for pos in ("p1", "p2"):
    for tag, (m, n) in res[pos].items():
        print(f"{pos:<4}{tag:<8}{m:>10.3f}{n:>6}")

print("\n=== 相对空场的比值 ===")
out = {}
for pos in ("p1", "p2"):
    if "empty" not in res[pos]:
        continue
    base = res[pos]["empty"][0]
    for tag, (m, n) in res[pos].items():
        if tag == "empty":
            continue
        r = m / base
        out[f"{pos}_{tag}"] = round(r, 4)
        print(f"  {pos} {tag:<6} ratio={r:.3f}  ({'+' if r>1 else ''}{(r-1)*100:.1f}%)")

print("\n=== 结论 ===")
w1 = out.get("p1_walk", float("nan"))
w2 = out.get("p2_walk", float("nan"))
print(f"  行走：P1(75cm) {w1:.3f} vs P2(40cm) {w2:.3f}  → {'符号相反 ✅' if (w1-1)*(w2-1) < 0 else '同号 ❌'}")
import json
json.dump({"means": {k: v[0] for p in res for k, v in res[p].items()},
           "ratios": out}, open(os.path.join(RAW, "two_height_signflip.json"), "w"),
          ensure_ascii=False, indent=2)
print("已写 raw/two_height_signflip.json")
