# -*- coding: utf-8 -*-
"""
WiFi CSI 串口接收与保存

用法：
    python receive.py --port COM12 --seconds 30 --out data.csv
    python receive.py --port COM12 --seconds 10 --no-save
    python receive.py --port COM12 --seconds 10 --no-save --debug   # 连非 CSI 行也打印

修复要点：
    打开串口后立即把 DTR / RTS 置为 False。
    否则 pyserial 默认拉高这两根线，EOB-ESP32 的自动复位电路会被触发，
    板子被拉进下载模式或持续复位 —— 表现为"串口能打开但收不到任何数据"。
"""
import argparse
import csv
import sys
import time

import numpy as np

# Windows 控制台默认 GBK，打印 emoji 会崩，统一切到 UTF-8
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# 注意：这里只放"非数据"的状态行前缀。
# 千万不要把 "CSI," 加进来 —— 那会把每一帧 CSI 数据当状态行跳过，导致 0 帧。
KNOWN_PREFIX = ("BOOT,", "READY,", "CONNECTING,", "AP_READY",
                "CSI_ON", "CSI_FAILED", "STAT,", "WAIT,", "ERROR,",
                "AP_START", "STA_JOIN", "STA_LEAVE")


def parse_csi_line(line: str):
    """
    解析一行 CSI 数据。
    输入：CSI,<rssi>,<len>,<hex>
    返回：(rssi, amplitude[np.ndarray]) 或 None
    """
    if not line.startswith("CSI,"):
        return None

    parts = line.split(",", 3)
    if len(parts) < 4:
        return None

    try:
        rssi = int(parts[1])
        n_bytes = int(parts[2])
        hex_str = parts[3].strip()
    except ValueError:
        return None

    if len(hex_str) < n_bytes * 2:
        n_bytes = len(hex_str) // 2
    if n_bytes <= 0:
        return None

    try:
        raw = bytes.fromhex(hex_str[: n_bytes * 2])
    except ValueError:
        return None

    # 每 2 字节一个子载波（imag, real）
    arr = np.frombuffer(raw, dtype=np.int8)
    if arr.size % 2 != 0:
        arr = arr[:-1]
    arr = arr.reshape(-1, 2)
    imag = arr[:, 0].astype(np.float32)
    real = arr[:, 1].astype(np.float32)
    amp = np.sqrt(real ** 2 + imag ** 2)
    return rssi, amp


def open_port(port, baud):
    """打开串口，并强制释放 DTR/RTS，避免把 ESP32 复位进下载模式

    顺序极其重要：
      1. 先 setRTS(False) —— 把 IO0 抬高（正常启动模式）
      2. 再 setDTR(False) —— 释放 EN（复位）
    如果反过来先放 DTR，EN 抬高时 IO0 还是低，板子会进入下载模式，
    表现为"串口能打开但一个字节都收不到"。
    """
    import serial

    ser = serial.Serial(port, baud, timeout=0.5)
    try:
        ser.setRTS(False)   # ★ 必须先
        ser.setDTR(False)   # ★ 后
    except Exception as e:
        print(f"[警告] 无法设置 DTR/RTS：{e}")
    return ser


def main():
    ap = argparse.ArgumentParser(description="WiFi CSI 串口接收")
    ap.add_argument("--port", required=True, help="串口名，如 COM12")
    ap.add_argument("--baud", type=int, default=921600, help="波特率，默认 921600")
    ap.add_argument("--seconds", type=float, default=30, help="采集时长（秒）")
    ap.add_argument("--out", default="csi_data.csv", help="输出 CSV 路径")
    ap.add_argument("--no-save", action="store_true", help="只统计不保存")
    ap.add_argument("--debug", action="store_true", help="打印所有非 CSI 行，便于排查")
    ap.add_argument("--settle", type=float, default=1.0,
                    help="打开端口后等待多少秒再开始（默认 1 秒，等板子稳定）")
    args = ap.parse_args()

    try:
        import serial  # noqa: F401
    except ImportError:
        print("缺少 pyserial，请先执行：")
        print("    pip install -r requirements.txt")
        sys.exit(1)

    print(f"打开串口 {args.port} @ {args.baud} ...")
    try:
        ser = open_port(args.port, args.baud)
    except Exception as e:
        print(f"打开串口失败：{e}")
        print()
        print("排查：")
        print("  1. 端口是否被 ESP-IDF monitor 占用（在 monitor 里按 Ctrl+] 退出）")
        print("  2. 端口号是否变了（插拔后 Windows 会重新分配）")
        print("  3. 驱动是否装好（设备管理器看有没有黄色感叹号）")
        sys.exit(1)

    print("[OK] 端口已打开，DTR/RTS 已释放")

    # 清空缓冲，等待板子稳定
    ser.reset_input_buffer()
    if args.settle > 0:
        time.sleep(args.settle)

    t0 = time.time()
    frame_id = 0
    n_ok = 0
    n_bad = 0
    rssi_list = []
    seen_prefixes = {}
    odd_lines = []

    f = None
    w = None
    if not args.no_save:
        f = open(args.out, "w", newline="", encoding="utf-8")
        w = csv.writer(f)
        print(f"保存到 {args.out}")

    print(f"开始采集 {args.seconds} 秒 ...（Ctrl+C 提前结束）\n")

    try:
        while time.time() - t0 < args.seconds:
            raw = ser.readline()
            if not raw:
                continue

            line = raw.decode("utf-8", errors="ignore").strip()
            if not line:
                continue

            # 统计前缀，方便诊断
            key = line.split(",")[0][:16]
            seen_prefixes[key] = seen_prefixes.get(key, 0) + 1

            # 设备状态行
            if line.startswith(KNOWN_PREFIX):
                print(f"[设备] {line}")
                continue

            parsed = parse_csi_line(line)
            if parsed is None:
                if line.startswith("CSI,"):
                    n_bad += 1
                else:
                    if args.debug:
                        print(f"[非CSI] {line[:100]}")
                    if len(odd_lines) < 8:
                        odd_lines.append(line[:100])
                continue

            rssi, amp = parsed
            elapsed = time.time() - t0
            n_ok += 1
            rssi_list.append(rssi)

            if w is not None:
                w.writerow([frame_id, f"{elapsed:.3f}", rssi, len(amp)]
                           + [f"{v:.2f}" for v in amp])

            frame_id += 1
            if frame_id % 100 == 0:
                rate = frame_id / elapsed if elapsed > 0 else 0
                print(f"  已收到 {frame_id} 帧 | {rate:.1f} Hz | "
                      f"RSSI {rssi} dBm | 子载波 {len(amp)}")

    except KeyboardInterrupt:
        print("\n用户中断")

    finally:
        elapsed = time.time() - t0
        try:
            ser.close()
        except Exception:
            pass
        if f is not None:
            f.close()

        print("\n" + "=" * 52)
        print("采集结束")
        print("=" * 52)
        print(f"  时长      : {elapsed:.1f} s")
        print(f"  有效帧    : {n_ok}")
        if elapsed > 0:
            print(f"  平均采样率: {n_ok / elapsed:.1f} Hz")
        print(f"  解析失败  : {n_bad}")
        if rssi_list:
            print(f"  RSSI      : 均值 {np.mean(rssi_list):.1f} dBm，"
                  f"范围 [{min(rssi_list)}, {max(rssi_list)}]")
        if not args.no_save:
            print(f"  已保存    : {args.out}")

        if seen_prefixes:
            print("\n  收到的行类型:")
            for k, v in sorted(seen_prefixes.items(), key=lambda x: -x[1]):
                print(f"    {k:<18} x{v}")

        print()
        if n_ok == 0:
            print("❌ 没有收到任何 CSI 数据")
            print()
            if odd_lines:
                print("  收到了一些无法识别的行，前几条：")
                for s in odd_lines:
                    print(f"    {s}")
                print()
                print("  如果这些行看起来像乱码 → 波特率不对，试试 --baud 115200")
                print("  如果完全空白            → 板子可能没在运行，按一下 RST 键")
            elif seen_prefixes:
                print("  只收到了设备状态行，没有 CSI。检查：")
                print("    - 是否出现 CSI_ON？没有的话看 ERROR,xxx")
                print("    - 是否出现 CSI_FAILED？说明 CSI 功能没开")
            else:
                print("  一条数据都没收到。按顺序排查：")
                print("    1. 按一下接收端板子的 RST 键，再看有没有 BOOT, 输出")
                print("    2. 按一下 TX 板的 RST，确认它在打印 sent N packets")
                print("    3. 确认选的是接收端（RX）的 COM 口，不是发射端")
                print("    4. 波特率确认是 921600（--baud 921600）")
        else:
            rate = n_ok / elapsed if elapsed > 0 else 0
            if rate < 20:
                print(f"⚠️  采样率偏低（{rate:.1f} Hz），检查 TX 发包频率")
            elif rate < 80:
                print(f"⚠️  采样率中等（{rate:.1f} Hz），可用但不理想")
            else:
                print(f"✅ 采样率良好（{rate:.1f} Hz）")


if __name__ == "__main__":
    main()
