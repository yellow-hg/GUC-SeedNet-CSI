# -*- coding: utf-8 -*-
r"""
守望 Seed 平台 · 串口实时 ingest（无板子时自动进入演示模式）

功能：COM 口 921600 读 CSI CSV 行 → 环形缓冲 → 每 200 帧滑窗推理
      → 存在/动作/跌倒/嵌入 → 见证链 + 向量库 + 控制台输出

用法：
  F:\newwork\.venv-gpu\Scripts\python.exe serial_ingest.py --port COM12
  F:\newwork\.venv-gpu\Scripts\python.exe serial_ingest.py --demo   # 无硬件演示（合成流）
"""
import os, sys, time, argparse, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

from seed_core import DualWatchman, WitnessChain, VectorStore, MODEL_PATH

try:
    import serial                      # pyserial
except ImportError:
    serial = None


def parse_csi_line(line: str):
    """解析一行 CSI CSV（幅度）；返回 np.float32[K] 或 None"""
    if "CSI_DATA" not in line and line.count(",") < 20:
        return None
    try:
        body = line.split("CSI_DATA")[-1].strip().strip(",")
        vals = [float(v) for v in body.split(",") if v != ""]
        if len(vals) < 32:
            return None
        return np.asarray(vals, np.float32)
    except ValueError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM12")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--demo", action="store_true", help="无硬件合成流演示")
    ap.add_argument("--win", type=int, default=200)
    ap.add_argument("--stride", type=int, default=100, help="滑窗步长（帧）")
    args = ap.parse_args()

    print(f"模型: {os.path.basename(MODEL_PATH)}")
    wm = DualWatchman()
    chain = WitnessChain()
    store = VectorStore()
    print(f"设备 {wm.dev}  arch={wm.arch}  就绪")

    buf = collections.deque(maxlen=args.win)
    n_frames = n_runs = 0

    if args.demo:
        print("\n[演示模式] 合成有人流（6.5 幅度 + 呼吸扰动），Ctrl+C 退出")
        rng = np.random.default_rng(1)
        t = 0
        try:
            while True:
                frame = (6.5 + 0.3 * np.sin(2 * np.pi * t / 25)
                         + rng.normal(0, 0.15, 64)).astype(np.float32)
                t += 1
                buf.append(frame)
                n_frames += 1
                if len(buf) == args.win and n_frames % args.stride == 0:
                    r = wm.predict(np.stack(buf))
                    n_runs += 1
                    print(f"  #{n_runs} presence={r['presence']} "
                          f"动作={r['activity']}({r['conf']:.2f}) "
                          f"拒识={r.get('abstain')} 漂移={r.get('drift')} "
                          f"相干={r['coherence']['score']}")
                    chain.add("sense", {"activity": r["activity"],
                                        "conf": r["conf"]})
                time.sleep(0.005)
        except KeyboardInterrupt:
            print(f"\n演示结束：{n_frames} 帧 / {n_runs} 次推理")
        return

    if serial is None:
        print("❌ 未安装 pyserial：F:\\newwork\\.venv-gpu\\Scripts\\pip "
              "install pyserial -i https://mirrors.aliyun.com/pypi/simple/")
        return
    try:
        ser = serial.Serial(args.port, args.baud, timeout=2)
    except Exception as e:
        print(f"❌ 打开 {args.port} 失败：{e}\n"
              f"   板子没插？用 --demo 先看演示模式。")
        return
    print(f"\n[{args.port} @ {args.baud}] 采集推理中，Ctrl+C 退出")
    try:
        while True:
            raw = ser.readline().decode("utf-8", errors="ignore")
            f = parse_csi_line(raw)
            if f is None:
                continue
            buf.append(f)
            n_frames += 1
            if len(buf) == args.win and n_frames % args.stride == 0:
                r = wm.predict(np.stack(buf))
                n_runs += 1
                tag = "🚨跌倒" if r.get("fall_alarm_confirmed") else \
                      ("有人" if r["presence"] else "无人")
                print(f"  #{n_runs} [{tag}] 动作={r['activity']}"
                      f"({r['conf']:.2f}) 拒识={r.get('abstain')} "
                      f"漂移={r.get('drift')}")
                chain.add("sense", {"tag": tag, "activity": r["activity"],
                                    "conf": r["conf"]})
                if r["fall_alarm_confirmed"]:
                    chain.add("fall_alarm", {"conf": r["conf"]})
    except KeyboardInterrupt:
        print(f"\n结束：{n_frames} 帧 / {n_runs} 次推理，事件已入见证链")
    finally:
        ser.close()


if __name__ == "__main__":
    main()
