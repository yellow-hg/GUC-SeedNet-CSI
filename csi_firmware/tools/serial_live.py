# -*- coding: utf-8 -*-
r"""
真机串口实时接入：COM12 收 CSI → 400 原始帧 @200Hz → 2× 块平均 @100Hz → 200 帧窗(2 s)
→ DualWatchman 推理 → data/live_state.json（看板读取）+ 见证链 + 跌倒告警

修复记录（2026-11-14 审计后）——原版三处缺陷导致"看板能看到数字但数字没意义"：
  1. 【口径错】直接攒 200 原始帧当窗口 = 200 Hz × 1 秒；
     而训练口径是 DS_OUR=2 降采样后 100 Hz × 200 帧 = 2 秒（unified_dataset.to_windows）。
     输入时长少一半、采样率高两倍 → 模型必然输出低置信度乱猜（实测 conf≈0.25）。
     本版缓存 RAW_NEED=400 原始帧 → 2× 块平均 → 200 帧 @100 Hz，与训练完全一致。
  2. 【崩溃】print 里带 🚨/⚠️，中文 Windows 控制台 cp936 编码 → UnicodeEncodeError → 退出码 1。
     本版开头 reconfigure stdout 为 utf-8/errors=replace。
  3. 【重复实例】两个 serial_live 同时抢 COM12，状态文件时有时无。
     本版加单实例锁（data/.serial_live.lock + PID 校验），第二个实例直接退出。

用法：
  F:\newwork\.venv-gpu\Scripts\python.exe serial_live.py [--port COM12] [--stride 3]
前置：TX(COM9) 固件在跑 SoftAP；PC 已连 CSI_AP 且有流量。
"""
import os
import sys
import time
import json
import argparse
import collections

# 必须在 import torch 之前设置：默认走 CPU。
# 原因：反复强杀进程后 CUDA 上下文可能僵死，DualWatchman 会在模型加载处无限阻塞；
# 而 CPU 推理实测 6.41 ms/窗（批 32），对 0.5 s 一次的推理节奏完全够用。
# 需要 GPU 时设 SEED_DEVICE=cuda。
if os.environ.get("SEED_DEVICE", "cpu").lower() != "cuda":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

# 必须先 reconfigure，否则下面 print 里的 emoji 会让脚本在 cp936 控制台上崩掉
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

_here = os.path.dirname(os.path.abspath(__file__))
_root = os.environ.get("WATCHMAN_ROOT") or os.path.dirname(os.path.dirname(_here))
for _p in (_here, os.path.join(_root, "watchman_seed"), os.path.join(_root, "deploy", "raspi"), _root):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np

import config
from seed_core import WitnessChain, VectorStore
import notify

HERE = os.path.dirname(os.path.abspath(__file__))
_DATA_DIR = os.environ.get("WATCHMAN_DATA_DIR") or os.path.join(_root, "watchman_seed", "data")
STATE_FILE = os.environ.get("WATCHMAN_STATE_FILE") or os.path.join(_DATA_DIR, "live_state.json")
LOCK_FILE = os.path.join(_DATA_DIR, ".serial_live.lock")

WIN = config.WIN          # 训练窗口帧数（config）
DECIM = config.DECIM          # 200 Hz -> 100 Hz（与 unified_dataset.DS_OUR 一致）
RAW_NEED = WIN * DECIM      # 400 个原始帧
ROOM = None                 # --room：多房间时把状态另写 data/rooms/<房间>.json


# ---------------- 纯 numpy 解析（Pi 上无 pandas / torch 也能跑） ----------------
def parse_csi_line(text):
    """固件行 `CSI,<rssi>,<len>,<hex>` → (rssi, int8 数组) 或 None。"""
    if not text:
        return None
    if not text.startswith("CSI,"):
        text = "CSI," + text
    parts = text.split(",", 3)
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
        raw = bytes.fromhex(hexs[:n_bytes * 2])
    except ValueError:
        return None
    arr = np.frombuffer(raw, dtype=np.int8)
    if arr.size % 2:
        arr = arr[:-1]
    return rssi, arr


def iq_to_amp_phase(iq):
    """int8 交错 IQ → (幅度, 相位)。串口推理只用到幅度。"""
    a = np.asarray(iq, dtype=np.float32)
    if a.size % 2:
        a = a[:-1]
    a = a.reshape(-1, 2)
    imag, real = a[:, 0], a[:, 1]
    amp = np.sqrt(real ** 2 + imag ** 2).astype(np.float32)
    phase = np.arctan2(imag, real).astype(np.float32)
    return amp, phase


def pad_subcarriers(a, n_sub=64):
    """把最后一维补零/裁剪到 64（支持 1D/2D）。"""
    a = np.asarray(a, dtype=np.float32)
    k = a.shape[-1]
    if k == n_sub:
        return a
    if k > n_sub:
        return a[..., :n_sub]
    pad_shape = a.shape[:-1] + (n_sub - k,)
    return np.concatenate([a, np.zeros(pad_shape, dtype=np.float32)], axis=-1)


def _pid_alive(pid):
    """跨平台判断 PID 是否存活（断电重启后的陈旧锁必须能自动清掉）。"""
    if os.name == "nt":
        try:
            import ctypes
            h = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))
            if h:
                ctypes.windll.kernel32.CloseHandle(h)
                return True
            return False
        except Exception:
            return True
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except Exception:
        return False


# ---------------- 单实例锁 ----------------
def acquire_lock():
    """返回 (True, None) 表示拿到锁；已有活着的实例则返回 (False, 旧PID)。"""
    os.makedirs(os.path.dirname(LOCK_FILE), exist_ok=True)
    if os.path.exists(LOCK_FILE):
        try:
            old = int(open(LOCK_FILE).read().strip())
            if old != os.getpid() and _pid_alive(old):
                return False, old
        except Exception:
            pass
        # 陈旧锁（断电/被强杀后残留）：清掉再拿
        try:
            os.remove(LOCK_FILE)
        except Exception:
            pass
    with open(LOCK_FILE, "w") as f:
        f.write(str(os.getpid()))
    return True, None


def release_lock():
    try:
        if os.path.exists(LOCK_FILE):
            if int(open(LOCK_FILE).read().strip()) == os.getpid():
                os.remove(LOCK_FILE)
    except Exception:
        pass


def write_state(r: dict):
    """原子写；Windows 上 seed_api 正在读时会 WinError 5，需重试 + 兜底

    这就是"看板跑几分钟就不更新"的真正原因：os.replace 被 reader 的句柄挡住，
    原版直接抛异常把整个进程干掉（exit 1）。
    """
    os.makedirs(os.path.dirname(STATE_FILE), exist_ok=True)
    tmp = STATE_FILE + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(r, f, ensure_ascii=False)
    except Exception:
        return
    for _ in range(25):                     # 最多等 0.5 s
        try:
            os.replace(tmp, STATE_FILE)
            _write_room_state(r)
            return
        except PermissionError:
            time.sleep(0.02)
        except Exception:
            break
    # 兜底：直接覆盖写（放弃原子性，保证不断流）
    for _ in range(3):
        try:
            with open(STATE_FILE, "w", encoding="utf-8") as f:
                json.dump(r, f, ensure_ascii=False)
            _write_room_state(r)
            return
        except PermissionError:
            time.sleep(0.05)
        except Exception:
            return


def _write_room_state(r: dict):
    """多房间：同一份结果再写 data/rooms/<room>.json（失败不影响主流）。"""
    if not ROOM:
        return
    try:
        import rooms as _rooms
        _rooms.write_state(ROOM, r)
    except Exception:
        pass


def decimate_block(raw_frames):
    """[400,K] @200Hz → 2× 块平均 → [200,K] @100Hz（等价于训练时的 amp[::2] 后再切窗）"""
    a = np.stack(list(raw_frames)[-RAW_NEED:]).astype(np.float32)
    n = (a.shape[0] // DECIM) * DECIM
    return a[:n].reshape(n // DECIM, DECIM, a.shape[1]).mean(axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=config.PORT_RX)
    ap.add_argument("--baud", type=int, default=config.BAUD)
    ap.add_argument("--stride", type=int, default=3,
                    help="每多少个原始帧推理一次（按 200Hz 折算，3≈1.5%% 开销）")
    ap.add_argument("--allow-multi", action="store_true",
                    help="跳过单实例检查（调试用）")
    ap.add_argument("--room", default=None,
                    help="多房间：房间名（与 watchman_seed/rooms.json 对应），状态另写 data/rooms/<房间>.json")
    ap.add_argument("--backend", choices=["dual", "onnx", "torch", "auto"], default="auto",
                    help="推理后端：auto=有 torch 用三模型、否则 onnx（默认）；"
                         "torch=强制三模型 Ensemble3；onnx=纯 onnxruntime（无 torch）；"
                         "dual=PC 双王（torch）")
    ap.add_argument("--onnx", default=None, help="onnx 模型路径（默认 raw/seednet_final.onnx）")
    ap.add_argument("--head", default=None, help="现场头 npz（默认 raw/onsite_head_super.npz）")
    ap.add_argument("--baseline", default=None, help="空场基线 JSON（默认 raw/amp_baseline_onsite.json）")
    ap.add_argument("--room-head", default=os.environ.get("WATCHMAN_ROOM_HEAD") or None,
                    help="房间专用头 npz（calibrate_on_pi.py 产出；默认读 WATCHMAN_ROOM_HEAD）")
    ap.add_argument("--threads", type=int, default=None, help="CPU 线程数（默认 OMP_NUM_THREADS 或 4）")
    ap.add_argument("--backend-check", action="store_true",
                    help="只加载推理后端并打印信息，不打开串口（安装/排错用）")
    args = ap.parse_args()

    global ROOM
    ROOM = args.room

    # 先加载后端：模型/依赖有问题时立刻失败，systemd 日志能直接看到原因
    if args.backend == "dual":
        from seed_core import DualWatchman
        wm = DualWatchman()
        backend_txt = f"DualWatchman（{wm.primary.arch} 主判 × {wm.cross.arch} 复核）"
    else:
        from infer_backend import create_backend, write_backend_info
        wm = create_backend(args.backend, room=args.room or "",
                            room_head=args.room_head, onnx_path=args.onnx,
                            head_path=args.head, baseline_json=args.baseline,
                            threads=args.threads, verbose=True)
        backend_txt = (f"{wm.backend.upper()} 后端"
                       f"（ensemble={bool(wm.ensemble)}, threads={wm.threads}）")
    print(f"后端就绪：{backend_txt}")
    try:
        if hasattr(wm, "info"):
            write_backend_info(wm, room=ROOM or "")
    except Exception as e:
        print(f"[backend] 写 backend_info 失败（忽略）: {e}")
    if args.backend_check:
        info = wm.info() if hasattr(wm, "info") else {"backend": "dual"}
        print("[backend-check] " + json.dumps({
            "backend": info.get("backend"),
            "ensemble": info.get("ensemble", False),
            "capabilities": info.get("capabilities"),
            "threads": info.get("threads"),
            "torch_loaded": "torch" in sys.modules,
            "route": getattr(wm, "route", getattr(wm, "backend", "dual")),
        }, ensure_ascii=False))
        return 0

    if not args.allow_multi:
        ok, other = acquire_lock()
        if not ok:
            print(f"⚠ 已有 serial_live 在运行（PID {other}），本实例退出。")
            print(f"  若确认那是残留进程，请先结束它："
                  f"Windows taskkill /PID {other} /F；Linux kill -9 {other}")
            return 2

    import serial
    print(f"打开 {args.port} @ {args.baud}（DTR/RTS 放开）")
    ser = serial.Serial(args.port, args.baud, timeout=0.2)
    ser.setRTS(False)
    ser.setDTR(False)
    time.sleep(0.1)
    ser.reset_input_buffer()

    chain = WitnessChain()
    store = VectorStore()
    print(f"推理后端：{backend_txt}")
    print(f"口径：{RAW_NEED} 原始帧 @~200Hz → 2× 块平均 → {WIN} 帧 @100Hz "
          f"= {WIN / 100.0:.1f} 秒窗（与训练一致）")

    buf_lines = bytearray()
    raw = collections.deque(maxlen=RAW_NEED)
    n_frames = n_win = n_badline = 0
    last_yield = 0
    _last_key = None
    t_stat = time.time()
    fps_cnt = 0
    fps_t0 = time.time()
    fps = 0.0
    try:
        while True:
            chunk = ser.read(8192)
            if chunk:
                buf_lines.extend(chunk)
                if len(buf_lines) > 65536:      # 垃圾行重同步
                    del buf_lines[:len(buf_lines) - 4096]
            while b"\n" in buf_lines:
                i = buf_lines.index(b"\n")
                line = bytes(buf_lines[:i])
                del buf_lines[:i + 1]
                text = line.decode("utf-8", errors="ignore").strip()
                if not text:
                    continue
                parsed = parse_csi_line(text if text.startswith("CSI,")
                                        else "CSI," + text)
                if parsed is None:
                    n_badline += 1
                    continue
                _rssi, iq = parsed
                amp, _ = iq_to_amp_phase(iq)
                if amp.size == 0:
                    n_badline += 1
                    continue
                amp64 = pad_subcarriers(amp)
                if amp64.shape[0] != 64:
                    n_badline += 1
                    continue
                raw.append(amp64)
                fps_cnt += 1
                n_frames += 1
                if time.time() - fps_t0 >= 1.0:
                    fps = fps_cnt / (time.time() - fps_t0)
                    fps_cnt = 0
                    fps_t0 = time.time()
                if len(raw) == RAW_NEED and n_frames - last_yield >= args.stride:
                    last_yield = n_frames
                    n_win += 1
                    win = decimate_block(raw)          # [200,64] @100Hz
                    r = wm.predict(win)
                    r["ts"] = time.strftime("%Y-%m-%dT%H:%M:%S")
                    r["fps"] = round(fps, 1)
                    r["win_seconds"] = round(WIN / 100.0, 2)
                    r["raw_fps"] = round(fps, 1)
                    write_state(r)
                    tag = ("🚨CONFIRMED" if r.get("fall_alarm_confirmed")
                           else ("⚠️WATCH" if r.get("fall_state") == "WATCH"
                                 else ("有人" if r["presence"] else "无人")))
                    # 日志节流：每 20 窗一行；跌倒状态变化时立即打
                    if (n_win % 20 == 0) or (r["fall_state"] != _last_key):
                        _last_key = r["fall_state"]
                        print(f"  #{n_win} [{tag}] 动作={r['final_activity']}"
                              f"({r['conf']:.2f}) amp={r['amp_mean']:.2f} "
                              f"fps={fps:.0f} 拒识={r.get('abstain')} "
                              f"漂移={r.get('drift')}")
                    if r.get("fall_alarm_confirmed"):
                        chain.add("fall_alarm", {"conf": r["conf"]})
                        notify.notify_fall(r)
                    if n_win % 10 == 0:
                        chain.add("sense", {"activity": r["final_activity"],
                                            "conf": r["conf"]})
            if time.time() - t_stat >= 15:
                # backend_info 心跳（/health 与看门狗据此判断后端/集成/线程）
                try:
                    if hasattr(wm, "info"):
                        from infer_backend import write_backend_info
                        write_backend_info(wm, room=ROOM or "")
                except Exception:
                    pass
                if n_frames == 0:
                    print("  ⚠ 15 秒无 CSI 帧：确认 RX 在打印 CSI 行、"
                          "PC 已连 CSI_AP 且有流量（ping 192.168.4.2）")
                else:
                    print(f"  · 累计 {n_frames} 帧 / {n_win} 窗 / 坏行 {n_badline} / "
                          f"{fps:.0f} fps")
                t_stat = time.time()
    except KeyboardInterrupt:
        print(f"\n结束：{n_frames} 帧 / {n_win} 窗 / 坏行 {n_badline}")
    finally:
        ser.close()
        release_lock()


if __name__ == "__main__":
    sys.exit(main() or 0)
