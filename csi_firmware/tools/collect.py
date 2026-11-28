# -*- coding: utf-8 -*-
r"""
阶段 03：CSI 数据集采集工具（一动作一文件，带质量校验）

用法示例:
    python collect.py --port COM12 --session room1 --label empty --segments 20
    python collect.py --port COM12 --session room1 --label walk  --segments 20
    python collect.py --port COM12 --session room1 --label sit   --segments 20

参数:
    --session   场景/会话名，如 room1 / room2 / lab
    --label     动作标签，如 empty / walk / sit / standup / wave / squat / fall
    --segments  录制段数（默认 20）
    --seconds   每段时长（默认 10 秒）
    --delay     段前准备时间（默认 5 秒）
    --port      串口（默认 COM12）
    --min-hz    质量门限（默认 150 Hz）

输出:
    raw/<session>_<label>_001.csv ... 每段一个文件
    raw/<session>_<label>_report.csv  采集报告

设计要点:
    1. 一段一个文件 → 彻底避免阶段 02 的标签噪声问题
    2. 每段前有倒计时 → 保证动作和录制对齐
    3. 采完立刻算采样率 → 不达标当场提示重录
    4. 报告 CSV 记录每段质量 → 后续可筛选
"""
import argparse
import csv
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import serial

# ---- 响铃提示：不用盯着屏幕也能知道什么时候开始/结束 ----
try:
    import winsound

    def beep_start():
        """开始录音：三声高音"""
        for _ in range(3):
            winsound.Beep(1000, 110)
            time.sleep(0.06)

    def beep_end():
        """录音结束：一声低音长响"""
        winsound.Beep(440, 420)

except ImportError:
    # 非 Windows 或 winsound 不可用时静默降级
    def beep_start():
        sys.stdout.write("\a")
        sys.stdout.flush()

    def beep_end():
        sys.stdout.write("\a")
        sys.stdout.flush()

LABELS = {
    "empty": "无人（背景噪声）",
    "walk": "来回走动",
    "sit": "坐着不动",
    "standup": "坐下起立反复",
    "wave": "站立挥手",
    "squat": "蹲下起立反复",
    "fall": "模拟跌倒后静止",
    # ↓ 核心对照实验（T601）用的易混淆负类：快速坐下必须能和跌倒区分开
    "fastsit": "快速坐下（不倒地，用来冒充跌倒）",
    # ↓ 与 ESP-Fi HAR 公开数据集对齐的三类（便于交叉对比）
    "run": "原地跑步（对齐 ESP-Fi HAR）",
    "turn": "原地转身（对齐 ESP-Fi HAR）",
    "jump": "原地跳跃（对齐 ESP-Fi HAR，也是跌倒的混淆项）",
}


def beep(msg, big=False):
    if big:
        print("\n" + "=" * 60)
        print(msg)
        print("=" * 60)
    else:
        print(msg)


def countdown(n, tip):
    """倒计时，每秒刷一行"""
    for i in range(n, 0, -1):
        sys.stdout.write(f"\r  准备 {i:>2} 秒 ...  {tip}")
        sys.stdout.flush()
        time.sleep(1.0)
    sys.stdout.write("\r" + " " * 78 + "\r")
    sys.stdout.flush()


# 固定的子载波数（固件已截断到 128 字节，但个别包更短，需要补零对齐）
N_SUB_FIXED = 64


def parse_csi(line):
    """
    解析一行 CSI，返回 (rssi, iq数组)。
    iq 是 imag/real 交替的原始 int8 值 —— 保存它就能后期算相位。
    """
    if not line.startswith("CSI,"):
        return None
    parts = line.split(",", 3)
    if len(parts) < 4:
        return None
    try:
        rssi = int(parts[1])
        n_bytes = int(parts[2])
        hexs = parts[3].strip()
    except ValueError:
        return None
    if len(hexs) < n_bytes * 2:
        n_bytes = len(hexs) // 2
    if n_bytes <= 0:
        return None
    try:
        raw = bytes.fromhex(hexs[: n_bytes * 2])
    except ValueError:
        return None
    arr = np.frombuffer(raw, dtype=np.int8)
    if arr.size % 2:
        arr = arr[:-1]

    # 对齐到固定长度 —— ESP32 收到的包长不固定（HT20 是 64 子载波，
    # 非 HT 包会更少），不补零的话 CSV 每行列数不一致，后面读不了
    out = np.zeros(N_SUB_FIXED * 2, dtype=np.int32)
    n = min(arr.size, N_SUB_FIXED * 2)
    out[:n] = arr[:n]
    return rssi, out


def record_segment(ser, seconds):
    """录一段，返回 (rows, meta)"""
    t0 = time.time()
    rows = []
    buf = bytearray()
    rssi_list = []
    n_sub_list = []

    while time.time() - t0 < seconds:
        chunk = ser.read(16384)
        if not chunk:
            continue
        buf.extend(chunk)
        while b"\n" in buf:
            i = buf.index(b"\n")
            raw = bytes(buf[:i])
            del buf[:i + 1]
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line:
                continue
            parsed = parse_csi(line)
            if parsed is None:
                continue
            rssi, iq = parsed
            n_sub = len(iq) // 2
            if n_sub <= 0:
                continue
            # 保存完整 I/Q（imag,real 交替，已对齐到固定 64 子载波）
            rows.append([len(rows), f"{time.time()-t0:.3f}", rssi, n_sub]
                        + iq.tolist())
            rssi_list.append(rssi)
            n_sub_list.append(n_sub)

    # 进度条收尾
    sys.stdout.write("\r" + " " * 78 + "\r")
    fs = len(rows) / seconds
    return rows, {
        "frames": len(rows),
        "fs": fs,
        "rssi_mean": float(np.mean(rssi_list)) if rssi_list else 0.0,
        "n_sub": int(np.median(n_sub_list)) if n_sub_list else 0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM12")
    ap.add_argument("--session", default="room1")
    ap.add_argument("--label", required=True, choices=list(LABELS.keys()))
    ap.add_argument("--segments", type=int, default=20)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--delay", type=float, default=5.0)
    ap.add_argument("--min-hz", type=float, default=150.0)
    ap.add_argument("--outdir", default="raw")
    ap.add_argument("--auto", action="store_true",
                    help="跳过开始前的回车确认（用于自动化测试）")
    ap.add_argument("--pre-delay", type=float, default=0.0,
                    help="第一段录制前的等待秒数。采 empty 类时用来留出离开房间的时间，"
                         "例如 --pre-delay 120")
    ap.add_argument("--start-index", type=int, default=1,
                    help="文件编号起始值。单独补采某一段时用，例如只补第 7 段："
                         "--segments 1 --start-index 7（写成 _007.csv，不覆盖前面的）")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    tip = LABELS[args.label]
    beep(f"阶段03 数据集采集", big=True)
    print(f"  场景    : {args.session}")
    print(f"  动作    : {args.label} —— {tip}")
    print(f"  段数    : {args.segments} 段 × {args.seconds:.0f} 秒")
    print(f"  串口    : {args.port}")
    print(f"  门限    : ≥ {args.min_hz:.0f} Hz")
    print()
    print(f"  【操作提示】每次看到「开始！」后，做 {tip}，")
    print(f"             坚持 {args.seconds:.0f} 秒，听到「停」就休息。")
    print()
    if not args.auto:
        input("  准备好后按回车开始 ...")

    ser = serial.Serial(args.port, 921600, timeout=0.2)
    ser.setRTS(False)
    ser.setDTR(False)
    time.sleep(0.5)
    ser.reset_input_buffer()

    # 出发倒计时：采 empty 类时，人需要离开房间，这段时间不能算进数据
    if args.pre_delay > 0:
        print()
        print(f"  ⏳ 出发倒计时 {args.pre_delay:.0f} 秒——现在请离开房间/走到远处，")
        print(f"     倒计时结束才开始录第一段（这段时间不计入数据）")
        print()
        remain = args.pre_delay
        while remain > 0:
            m, s = divmod(int(remain), 60)
            sys.stdout.write(f"\r     还剩 {m:02d}:{s:02d} ...   ")
            sys.stdout.flush()
            step = min(1.0, remain)
            time.sleep(step)
            remain -= step
        sys.stdout.write("\r" + " " * 40 + "\r")
        print("  ✅ 开始录制")

    report = []
    ok = 0

    for seg in range(args.start_index, args.start_index + args.segments):
        beep(f"第 {seg}/{args.segments} 段", big=False)
        countdown(int(args.delay), f"准备做：{tip}")

        sys.stdout.write(f"  ▶ 开始！做「{tip}」...")
        sys.stdout.flush()
        beep_start()
        rows, meta = record_segment(ser, args.seconds)
        beep_end()

        fname = f"{args.session}_{args.label}_{seg:03d}.csv"
        path = os.path.join(args.outdir, fname)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerows(rows)

        good = meta["fs"] >= args.min_hz
        if good:
            ok += 1

        flag = "✅" if good else "⚠️ "
        print(f"  {flag} {fname}  {meta['frames']} 帧  "
              f"{meta['fs']:.1f} Hz  RSSI {meta['rssi_mean']:.0f} dBm  "
              f"子载波 {meta['n_sub']}")

        if not good:
            print(f"      ⚠️  采样率低于 {args.min_hz:.0f} Hz，建议重录这一段")

        report.append({
            "file": fname, "segment": seg,
            "frames": meta["frames"], "fs": f"{meta['fs']:.1f}",
            "rssi": f"{meta['rssi_mean']:.1f}",
            "n_sub": meta["n_sub"],
            "ok": "Y" if good else "N",
        })

        if seg < args.segments:
            time.sleep(1.5)

    ser.close()

    # 报告
    rp = os.path.join(args.outdir, f"{args.session}_{args.label}_report.csv")
    with open(rp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "segment", "frames",
                                          "fs", "rssi", "n_sub", "ok"])
        w.writeheader()
        w.writerows(report)

    beep("采集完成", big=True)
    print(f"  合格段数 : {ok}/{args.segments}")
    avg_fs = np.mean([float(r["fs"]) for r in report])
    print(f"  平均采样率: {avg_fs:.1f} Hz")
    print(f"  数据目录 : {os.path.abspath(args.outdir)}")
    print(f"  报告     : {rp}")
    print()
    if ok < args.segments:
        print(f"  ⚠️  有 {args.segments - ok} 段质量不达标，建议重录")
    else:
        print("  ✅ 全部达标")


if __name__ == "__main__":
    main()
