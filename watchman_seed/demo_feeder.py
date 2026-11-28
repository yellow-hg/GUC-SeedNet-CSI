# -*- coding: utf-8 -*-
r"""看板演示供给器：合成 CSI 流（有人/走动/偶发跌倒）→ 推理 → live_state
让看板在无硬件时也有活数据滚动。Ctrl+C 退出。"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import collections

from seed_core import DualWatchman
import live_state
import notify

rng = np.random.default_rng(3)
t = 0
SCENARIOS = [
    ("有人·走动", 6.5, 0.30, 0.25),
    ("有人·走动", 6.5, 0.30, 0.25),
    ("有人·坐姿", 7.2, 0.10, 0.25),
    ("有人·走动", 6.5, 0.30, 0.25),
    ("空房间",   9.25, 0.05, 0.25),
    ("有人·走动", 6.5, 0.30, 0.25),
]

wm = DualWatchman()
print(f"DualWatchman 就绪（{wm.primary.arch} 主判 × {wm.cross.arch} 复核）")
print("喂入合成 CSI 流，每 100 帧（≈2 秒）推理一次，Ctrl+C 退出")

buf = collections.deque(maxlen=200)
n = 0
try:
    while True:
        scen, base, amp_mod, period = SCENARIOS[(t // 200) % len(SCENARIOS)]
        f = (base + amp_mod * np.sin(2 * np.pi * t / (period * 50))
             + rng.normal(0, 0.15, 64)).astype(np.float32)
        t += 1
        buf.append(f)
        if len(buf) == 200 and t % 100 == 0:
            r = wm.predict(np.stack(buf))
            r["scenario"] = scen
            live_state.update(r, fps=1 / 0.20)
            tag = "🚨跌倒" if r.get("fall_state") == "CONFIRMED" else \
                  ("⚠️WATCH" if r.get("fall_state") == "WATCH" else
                   ("有人" if r["presence"] else "无人"))
            print(f"  [{scen}] presence={r['presence']} "
                  f"动作={r['final_activity']}({r['conf']:.2f}) "
                  f"跌倒={r['fall_state']} 一致={r['agreement']}")
            if r.get("fall_state") == "CONFIRMED":
                notify.notify_fall(r)
        time.sleep(0.02)
except KeyboardInterrupt:
    print("\n演示供给器退出")
