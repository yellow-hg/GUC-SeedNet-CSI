# -*- coding: utf-8 -*-
r"""
守望 Seed 平台 · MQTT / Home Assistant 语义桥接

把感知输出映射为 RuView 风格语义实体，发布到 MQTT（Home Assistant 可自动发现）：
  watchman/seed/presence        ON/OFF
  watchman/seed/activity        行走/跌倒/坐着…
  watchman/seed/fall_risk       ON（跌倒告警确认）
  watchman/seed/no_movement     ON（连续 N 窗无位移）
  watchman/seed/room_active     ON/OFF
  watchman/seed/drift           0~1

用法：
  --demo                 无硬件/无 broker 演示（仅打印语义状态）
  --broker 127.0.0.1     接入真实 MQTT（HA 的 mosquitto）
  --port COM12           接真实串口流；缺省合成流
"""
import os, sys, time, argparse, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

from seed_core import DualWatchman, WitnessChain, MODEL_PATH

import config  # noqa: E402


class SemanticState:
    """感知输出 → RuView 风格语义实体（HA 友好的枚举状态）"""
    def __init__(self, no_move_windows: int = 30):
        self.no_move_windows = no_move_windows
        self.recent = collections.deque(maxlen=no_move_windows)

    def update(self, r: dict) -> dict:
        self.recent.append((r["amp_mean"], r["activity"]))
        moved = len(set(round(a, 2) for a, _ in self.recent)) > 2 or \
            any(a != "无人" and a != "坐着" for _, a in self.recent)
        return {
            "presence": "ON" if r["presence"] else "OFF",
            "activity": r["activity"],
            "fall_risk": "ON" if (r["activity"] == "跌倒"
                                  and r["conf"] >= 0.5
                                  and not r.get("abstain", False)) else "OFF",
            "no_movement": "OFF" if moved else "ON",
            "room_active": "ON" if r["presence"] else "OFF",
            "drift": r.get("drift", 0.0),
            "coherence": r["coherence"]["score"],
            "abstain": r.get("abstain", False),
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--broker", default=None, help="MQTT broker 地址")
    ap.add_argument("--port", default=config.PORT_RX)
    args = ap.parse_args()

    print(f"模型: {os.path.basename(MODEL_PATH)}")
    wm = DualWatchman()
    chain = WitnessChain()
    sem = SemanticState()

    mqtt = None
    if args.broker:
        try:
            import paho.mqtt.client as mqtt_lib
            mqtt = mqtt_lib.Client(client_id="watchman-seed")
            mqtt.connect(args.broker, 1883, keepalive=60)
            mqtt.loop_start()
            print(f"MQTT 已连接 {args.broker}:1883 → watchman/seed/#")
        except Exception as e:
            print(f"⚠ MQTT 连接失败（转 stub 模式）：{e}")

    def publish(states: dict):
        line = "  ".join(f"{k}={v}" for k, v in states.items()
                         if k != "drift")
        print(f"  [{time.strftime('%H:%M:%S')}] {line}  drift={states['drift']}")
        if mqtt is not None:
            for k, v in states.items():
                mqtt.publish(f"watchman/seed/{k}", str(v), retain=True)

    rng = np.random.default_rng(2)
    buf = collections.deque(maxlen=200)
    t = 0
    print("运行中，Ctrl+C 退出（--demo 为合成有人流）")
    try:
        while True:
            frame = (6.5 + 0.3 * np.sin(2 * np.pi * t / 25)
                     + rng.normal(0, 0.15, 64)).astype(np.float32)
            t += 1
            buf.append(frame)
            if len(buf) == 200 and t % 100 == 0:
                r = wm.predict(np.stack(buf))
                st = sem.update(r)
                publish(st)
                chain.add("semantic", st)
            time.sleep(0.005)
    except KeyboardInterrupt:
        print("\n结束（事件已入见证链）")
    finally:
        if mqtt is not None:
            mqtt.loop_stop(); mqtt.disconnect()


if __name__ == "__main__":
    main()
