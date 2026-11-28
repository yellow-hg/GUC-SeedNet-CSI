# -*- coding: utf-8 -*-
r"""
守望 · 树莓派端推理（ONNX Runtime，无 torch 依赖）

数据流：串口/演示 → 原始帧环形缓冲(200Hz) → 2× 块平均降采样(100Hz) → 200 帧窗(2 s)
      → 逐时刻功率归一化 → ONNX(SeedNet 全能王) → 语义状态 → 控制台 + 可选 MQTT

修复记录（2026-11-14 审计后）——原版有三处会让真板子接不进去：
  1. 解析 "CSI_DATA"（旧 ESP-Fi 格式），而本固件实际输出 `CSI,<rssi>,<len>,<hex>`
     （csi_rx/main/main.c:92）→ 真板子每一帧都被丢弃。本版按固件真实格式解析 I/Q。
  2. 不做 200→100 Hz 降采样，直接攒 200 帧 = 1 秒；训练口径是 100 Hz × 200 帧 = 2 秒。
     本版先缓存 400 原始帧，2× 块平均后取 200 帧。
  3. ONNX 默认路径指向 watchman_seed/seednet_final.onnx（不存在）。
     本版按 SEED_ONNX → tools/raw/ → 本目录 的顺序查找，并检查 .onnx.data 外部权重。

依赖（树莓派 64 位 OS）：
  pip3 install onnxruntime numpy pyserial paho-mqtt
用法：
  python3 pi_infer.py --source demo
  python3 pi_infer.py --source serial --port /dev/ttyUSB0 --baud 921600
  python3 pi_infer.py --source serial --broker 127.0.0.1
"""
import os
import sys
import json
import time
import argparse
import collections

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.join(HERE, "..", "csi_firmware", "tools")
if os.path.abspath(TOOLS) not in sys.path:
    sys.path.insert(0, os.path.abspath(TOOLS))

import config  # noqa: E402
FS_RAW = 200.0                   # 固件发送率（实测 199~245 Hz）
DECIM = 2                        # 200 Hz -> 100 Hz（与训练 DS_OUR=2 一致）
WIN = 200                        # 训练窗口 200 帧 @100 Hz = 2 秒
RAW_NEED = WIN * DECIM           # 需要 400 个原始帧

UNIFIED_CN = config.UNIFIED_CN
FALL_IDX = 7


def find_onnx():
    cands = []
    env = os.environ.get("SEED_ONNX")
    if env:
        cands.append(env)
    cands.append(os.path.join(HERE, "..", "csi_firmware", "tools", "raw",
                              "seednet_final.onnx"))
    cands.append(os.path.join(HERE, "seednet_final.onnx"))
    for p in cands:
        p = os.path.abspath(p)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(
        "找不到 seednet_final.onnx，请用 --onnx 或环境变量 SEED_ONNX 指定。"
        f"已尝试: {[os.path.abspath(c) for c in cands]}")


def load_baseline(cli_value):
    """空场幅度基线：优先 amp_baseline.json 实测值，其次命令行，最后 9.15"""
    if cli_value is not None:
        return float(cli_value), "cli"
    p = config.AMP_BASELINE_JSON
    p = os.path.abspath(p)
    if os.path.exists(p):
        try:
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
            for k in ("amp_mean", "A0", "baseline", "mean"):
                if k in d:
                    return float(d[k]), os.path.basename(p)
        except Exception:
            pass
    return 9.15, "default"


def csibench_norm(x: np.ndarray) -> np.ndarray:
    """与 PC 端 unified_dataset.csibench_norm 完全一致  x:[T,K]"""
    p = x.astype(np.float32) ** 2
    return p / (p.sum(axis=1, keepdims=True) + 1e-9)


def parse_fw_line(line: str):
    """解析固件行 `CSI,<rssi>,<len>,<hex>` → (rssi, amp[K])，失败返回 None"""
    if not line.startswith("CSI,"):
        return None
    parts = line.strip().split(",")
    if len(parts) < 4:
        return None
    try:
        rssi = int(parts[1])
        n = int(parts[2])
    except ValueError:
        return None
    hx = parts[3]
    n = min(n, len(hx) // 2)
    if n <= 0:
        return None
    try:
        raw = bytes.fromhex(hx[:2 * n])
    except ValueError:
        return None
    iq = np.frombuffer(raw, dtype=np.int8).astype(np.float32)
    k = len(iq) // 2
    if k == 0:
        return None
    amp = np.sqrt(iq[0:2 * k:2] ** 2 + iq[1:2 * k:2] ** 2)
    return rssi, amp


def decimate_block(raw_frames):
    """[400,K] @200Hz → 块平均 → [200,K] @100Hz（与训练 amp[::2] 同义）"""
    a = np.stack(list(raw_frames)[-RAW_NEED:])       # [400,K]；deque 不支持切片
    n = (a.shape[0] // DECIM) * DECIM
    return a[:n].reshape(n // DECIM, DECIM, a.shape[1]).mean(axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="demo", choices=["demo", "serial"])
    ap.add_argument("--port", default="/dev/ttyUSB0")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--broker", default=None, help="MQTT broker，如 127.0.0.1")
    ap.add_argument("--onnx", default=None)
    ap.add_argument("--baseline", type=float, default=None,
                    help="不传则读 amp_baseline.json，再退回 9.15")
    ap.add_argument("--gate-ratio", type=float, default=0.88,
                    help="幅度均值/基线 < 该值 判为有人")
    ap.add_argument("--every", type=int, default=100,
                    help="每多少个原始帧做一次推理（100 帧 ≈ 0.5 s）")
    args = ap.parse_args()

    import onnxruntime as ort

    onnx_path = args.onnx or find_onnx()
    ext = onnx_path + ".data"
    if not os.path.exists(ext):
        print(f"⚠ 未找到外部权重 {os.path.basename(ext)}；"
              f"若加载报 external data 错，请把它与 .onnx 放在同一目录")
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    print(f"ONNX 就绪: {os.path.basename(onnx_path)} "
          f"({os.path.getsize(onnx_path) / 1024:.0f} KB)")

    baseline, src = load_baseline(args.baseline)
    print(f"空场基线 {baseline:.3f}（来源 {src}），门限比值 {args.gate_ratio}")
    print(f"口径：{FS_RAW:.0f} Hz 原始 → 2× 块平均 → {WIN} 帧窗（{WIN / (FS_RAW / DECIM):.1f} s）")

    raw_buf = collections.deque(maxlen=RAW_NEED)
    st = {"n_raw": 0, "n_infer": 0, "fall_hits": 0}

    def infer(raw_frames):
        win = decimate_block(raw_frames)             # [200,K]
        k = win.shape[1]
        if k < 64:                                   # 补齐到 64 子载波（训练口径）
            win = np.pad(win, ((0, 0), (0, 64 - k)))
        p = csibench_norm(win)                       # [200,64]
        csi = p.T[None, None].astype(np.float32)     # [1,1,64,200]（SeedNet ONNX 输入 rank=4）
        act, emb = sess.run(["act_prob", "embed"], {"csi": csi})
        act = act[0]
        mean_amp = float(np.mean(win))
        ratio = mean_amp / baseline
        present = ratio < args.gate_ratio
        idx = int(act.argmax())
        # 存在门控：判为无人时不给动作类别，避免"空房间输出转身"
        activity = UNIFIED_CN[idx] if present else "无人"
        fall = bool(present and idx == FALL_IDX and float(act.max()) >= 0.5)
        if fall:
            st["fall_hits"] += 1
        return {"presence": present, "ratio": round(ratio, 3),
                "amp_mean": round(mean_amp, 3), "activity": activity,
                "conf": round(float(act.max()), 3), "fall": fall,
                "embed_dim": int(emb.shape[1])}

    def report(r):
        st["n_infer"] += 1
        flag = "🚨 跌倒" if r["fall"] else ""
        print(f"  presence={r['presence']}  动作={r['activity']}"
              f"({r['conf']:.2f})  比值={r['ratio']:.2f}  {flag}")

    if args.source == "demo":
        print("[演示模式] 合成 200Hz 有人流，Ctrl+C 退出")
        rng = np.random.default_rng(1)
        t = 0
        try:
            while True:
                f = (6.5 + 0.3 * np.sin(2 * np.pi * t / 50)
                     + rng.normal(0, 0.15, 64)).astype(np.float32)
                t += 1
                raw_buf.append(f)
                st["n_raw"] += 1
                if len(raw_buf) == RAW_NEED and st["n_raw"] % args.every == 0:
                    report(infer(raw_buf))
                time.sleep(0.005)
        except KeyboardInterrupt:
            print(f"\n演示结束：原始帧 {st['n_raw']}，推理 {st['n_infer']} 次")
        return

    import serial
    try:
        ser = serial.Serial(args.port, args.baud, timeout=2)
    except Exception as e:
        print(f"❌ 打开 {args.port} 失败: {e}")
        return
    print(f"[{args.port} @ {args.baud}] 实时推理中，Ctrl+C 退出")
    bad = 0
    try:
        while True:
            line = ser.readline().decode("utf-8", errors="ignore").strip()
            parsed = parse_fw_line(line)
            if parsed is None:
                if line:
                    bad += 1
                continue
            rssi, amp = parsed
            raw_buf.append(amp)
            st["n_raw"] += 1
            if len(raw_buf) == RAW_NEED and st["n_raw"] % args.every == 0:
                report(infer(raw_buf))
    except KeyboardInterrupt:
        print(f"\n结束：原始帧 {st['n_raw']}，推理 {st['n_infer']}，"
              f"丢弃行 {bad}，跌倒命中 {st['fall_hits']}")
    finally:
        ser.close()


if __name__ == "__main__":
    main()
