# -*- coding: utf-8 -*-
r"""
calibrate_on_pi.py —— 在树莓派 5 上做现场校准（只训线性头，全程 CPU）

流程（默认 9 类 × 10 段 × 3 秒 ≈ 4.5 分钟采集 + <5 秒训练）：
  1. 空场 25 秒（可选，--baseline）→ 记录 amp_baseline；
  2. 每类 10 段动作（倒计时，段长 --seconds）；
  3. 用 ONNX/torch 骨干抽 embedding（默认 onnx，无 torch 也能跑）；
  4. numpy 训练 softmax 线性头（标准化 + L2，300 轮全批，秒级）；
  5. 按段互斥切分训练/验证（同一段窗口绝不跨集），打印 holdout 准确率；
  6. 存 raw/onsite_head_<room>.npz（格式与 ensemble3._HeadModel 一致）。

用法：
  sudo python calibrate_on_pi.py --port /dev/ttyUSB0 --room 主卧
  python calibrate_on_pi.py --backend onnx --port /dev/ttyUSB0
  python calibrate_on_pi.py --from-csv raw --room test     # 离线复用 CSV（测试/无板）
  python calibrate_on_pi.py --self-test                   # 合成数据自检

说明：
  * 训练只动线性头（9×128+9 参数），不动骨干；因此 Pi 上 <3 分钟（训练通常 <5 秒）
  * 头是"现场校准口径"，不是零样本：换房间需重采；数据集仅 1 受试者 1 位置时
    跨位置/跨人效果未验证
  * 采集需要串口权限（dialout）；无板时用 --from-csv 或 --self-test 验证流程
"""
import os
import sys
import json
import time
import argparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("WATCHMAN_ROOT") or os.path.dirname(os.path.dirname(HERE))
for _p in (HERE, os.path.join(ROOT, "csi_firmware", "tools"),
           os.path.join(ROOT, "watchman_seed")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

CN9 = ["无人", "行走", "跑步", "转身", "跳跃", "挥手", "蹲下", "跌倒", "坐着"]
CLASS_ALIASES = {
    "empty": "无人", "none": "无人", "walk": "行走", "run": "跑步",
    "turn": "转身", "jump": "跳跃", "wave": "挥手", "squat": "蹲下",
    "crouch": "蹲下", "fall": "跌倒", "sit": "坐着", "stand": "坐着",
    "standing": "坐着", "sit_down": "坐着",
}


def _sanitize(name):
    bad = '<>:"/\\|?* '
    return "".join("_" if c in bad else c for c in str(name)).strip() or "room"


def _softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / (e.sum(axis=1, keepdims=True) + 1e-12)


def train_head(X, y, n_class=9, epochs=300, lr=0.15, l2=1e-3, seed=0):
    """标准化 + numpy softmax 回归；返回 (coef[9,128], intercept[9], mu, sd, train_acc)。"""
    X = np.asarray(X, np.float32)
    y = np.asarray(y, np.int64)
    mu = X.mean(axis=0)
    sd = X.std(axis=0) + 1e-6
    Z = (X - mu) / sd
    Z = np.hstack([Z, np.ones((len(Z), 1), np.float32)])
    C = n_class
    W = np.zeros((Z.shape[1], C), np.float32)
    Y = np.zeros((len(y), C), np.float32)
    Y[np.arange(len(y)), y] = 1.0
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    for ep in range(epochs):
        # 小批量（64）加快收敛；样本少时同样秒级
        rng.shuffle(idx)
        for s in range(0, len(idx), 64):
            b = idx[s:s + 64]
            p = _softmax(Z[b] @ W)
            W -= lr * (Z[b].T @ (p - Y[b]) / len(b) + l2 * W)
    p = _softmax(Z @ W)
    acc = float((p.argmax(1) == y).mean())
    return (W[:-1].T.astype(np.float32), W[-1].astype(np.float32),
            mu.astype(np.float32), sd.astype(np.float32), acc)


def save_head(path, coef, intercept, mu, sd, classes, acc, protocol, room,
              amp_baseline, n_segments, n_windows):
    idx = [CN9.index(c) for c in classes]
    np.savez(path,
             coef=coef.astype(np.float32),
             intercept=intercept.astype(np.float32),
             classes=np.array(classes, dtype=object),
             class_indices=np.array(idx, np.int64),
             scaler_mean=mu.astype(np.float32),
             scaler_scale=sd.astype(np.float32),
             amp_baseline=np.array(float(amp_baseline), np.float32),
             acc=np.array(float(acc), np.float32),
             protocol=np.array(protocol),
             created=np.array(time.strftime("%Y-%m-%d %H:%M:%S")),
             room=np.array(str(room)),
             n_segments=np.array(int(n_segments), np.int64),
             n_windows=np.array(int(n_windows), np.int64))
    return path


def load_head(path):
    z = np.load(path, allow_pickle=True)
    return z


def check_head(path):
    """用 ensemble3._HeadModel 实际加载一次，确保格式兼容。"""
    try:
        from pathlib import Path
        from ensemble3 import _HeadModel
        hm = _HeadModel(Path(path))
        return {"classes": hm.classes, "acc": hm.acc,
                "shape": list(hm.coef.shape)}
    except Exception as e:
        return {"error": str(e)}


def _windows_from_amp(amp, win=200, stride=100):
    a = np.asarray(amp, np.float32)
    if a.ndim != 2:
        return []
    if a.shape[1] < 64:
        from onnx_infer import pad_subcarriers
        a = pad_subcarriers(a)
    out = []
    for s in range(0, max(1, len(a) - win + 1), stride):
        w = a[s:s + win]
        if w.shape == (win, 64):
            out.append(w)
    if not out and len(a) >= win:
        out.append(a[:win])
    return out


def _labels_from_name(name):
    low = name.lower()
    for key in sorted(CLASS_ALIASES, key=len, reverse=True):
        if key in low:
            return CLASS_ALIASES[key]
    return None


# ---------------------------------------------------------------------------
# 采集（串口）
# ---------------------------------------------------------------------------
def capture_serial(port, baud, k, seconds, do_baseline=False):
    import serial
    from serial_live import parse_csi_line, iq_to_amp_phase, pad_subcarriers

    ser = serial.Serial(port, baud, timeout=0.2)
    ser.setRTS(False)
    ser.setDTR(False)
    time.sleep(0.1)
    ser.reset_input_buffer()
    buf = bytearray()

    def read_frames(need):
        frames = []
        nonlocal buf
        t0 = time.time()
        while len(frames) < need and time.time() - t0 < need / 150.0 + 8:
            chunk = ser.read(8192)
            if chunk:
                buf.extend(chunk)
                if len(buf) > 131072:
                    del buf[:len(buf) - 8192]
            while b"\n" in buf:
                i = buf.index(b"\n")
                line = bytes(buf[:i])
                del buf[:i + 1]
                text = line.decode("utf-8", errors="ignore").strip()
                if not text:
                    continue
                parsed = parse_csi_line(text if text.startswith("CSI,") else "CSI," + text)
                if parsed is None:
                    continue
                _r, iq = parsed
                amp = pad_subcarriers(iq_to_amp_phase(iq)[0])
                if amp.shape[0] == 64:
                    frames.append(amp)
        return frames

    data = {"baseline": [], "classes": {c: [] for c in CN9}}
    try:
        if do_baseline:
            print(f"\n空场基线：请所有人离开房间，{25} 秒后采集…")
            frames = read_frames(25 * 200)
            data["baseline"] = frames
            print(f"  基线帧数：{len(frames)}，amp_mean={np.mean([f.mean() for f in frames]):.2f}")
        for c in CN9:
            print(f"\n=== 类别「{c}」：{k} 段 × {seconds} 秒 ===")
            for i in range(k):
                print(f"  [{i + 1}/{k}] 准备…", end="", flush=True)
                for t in range(3, 0, -1):
                    print(f" {t}", end="", flush=True)
                    time.sleep(1)
                print(" 开始", end="", flush=True)
                frames = read_frames(seconds * 200)
                print(f" 完成（{len(frames)} 帧）")
                data["classes"][c].append(frames)
    finally:
        ser.close()
    return data


# ---------------------------------------------------------------------------
def build_dataset(data, backend):
    X, y, segs, labels = [], [], [], []
    seg_id = 0
    for c, seg_list in data["classes"].items():
        for frames in seg_list:
            # 串口采集：frames = 逐帧 [64] 列表；--from-csv：frames = [T,64] 矩阵
            if isinstance(frames, np.ndarray) and frames.ndim == 2:
                amp = np.asarray(frames, np.float32)
            else:
                if len(frames) < 200:
                    continue
                a = np.stack(frames).astype(np.float32)
                n = (a.shape[0] // 2) * 2
                amp = a[:n].reshape(n // 2, 2, 64).mean(axis=1)   # 200Hz → 100Hz
            ws = _windows_from_amp(amp)
            for w in ws:
                X.append(backend.embed(w).reshape(-1))
                y.append(CN9.index(c))
                segs.append(seg_id)
                labels.append(c)
            seg_id += 1
    return np.asarray(X, np.float32), np.asarray(y, np.int64), np.asarray(segs), labels


def split_by_segment(y, segs, val_ratio=0.2, seed=0):
    rng = np.random.default_rng(seed)
    train_idx, val_idx = [], []
    for c in np.unique(y):
        sids = np.unique(segs[y == c])
        rng.shuffle(sids)
        n_val = max(1, int(round(len(sids) * val_ratio)))
        val_s = set(sids[:n_val].tolist())
        m = y == c
        for i in np.where(m)[0]:
            (val_idx if segs[i] in val_s else train_idx).append(int(i))
    return np.array(train_idx), np.array(val_idx)


def from_csv_dir(path, backend):
    import glob
    from onnx_infer import amp_from_csv
    data = {"baseline": [], "classes": {c: [] for c in CN9}}
    files = sorted(glob.glob(os.path.join(path, "*.csv")))
    used = 0
    for f in files:
        c = _labels_from_name(os.path.basename(f))
        if c is None:
            continue
        try:
            amp = amp_from_csv(f)
        except Exception:
            continue
        data["classes"][c].append(amp)
        used += 1
    print(f"[from-csv] 使用 {used} 个 CSV，类别："
          + ", ".join(f"{c}:{len(v)}" for c, v in data["classes"].items() if v))
    return data


def self_test(out_dir):
    print("[self-test] 合成 9 类 embedding，训练线性头…")
    rng = np.random.default_rng(0)
    centers = rng.normal(0, 1.0, (9, 128)).astype(np.float32)
    X, y, segs = [], [], []
    for c in range(9):
        for s in range(10):
            for _w in range(2):
                X.append((centers[c] + rng.normal(0, 0.18, 128)).astype(np.float32))
                y.append(c); segs.append(c * 10 + s)
    X, y, segs = np.asarray(X), np.asarray(y), np.asarray(segs)
    tr, va = split_by_segment(y, segs)
    coef, b, mu, sd, tr_acc = train_head(X[tr], y[tr])
    p = _softmax(((X[va] - mu) / sd) @ coef.T + b)
    va_acc = float((p.argmax(1) == y[va]).mean())
    classes = CN9
    path = os.path.join(out_dir, "onsite_head_selftest.npz")
    save_head(path, coef, b, mu, sd, classes, va_acc,
              "synthetic self-test", "selftest", 9.15, 90, len(X))
    chk = check_head(path)
    print(f"[self-test] train_acc={tr_acc:.3f} holdout={va_acc:.3f} "
          f"n={len(X)} segments={len(set(segs))} -> {path}")
    print(f"[self-test] _HeadModel 加载: {chk}")
    return 0 if "error" not in chk and va_acc >= 0.9 else 1


# ---------------------------------------------------------------------------
def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="守望 · Pi 5 现场校准（只训线性头，CPU）")
    ap.add_argument("--port", default="/dev/ttyUSB0")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--k", type=int, default=10, help="每类段数（默认 10）")
    ap.add_argument("--seconds", type=float, default=3.0, help="每段秒数（默认 3）")
    ap.add_argument("--room", default="room", help="房间名（生成 onsite_head_<room>.npz）")
    ap.add_argument("--out", default=None, help="输出 npz 路径（默认 raw/onsite_head_<room>.npz）")
    ap.add_argument("--backend", choices=["auto", "onnx", "torch"], default="auto")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--from-csv", default=None, help="离线：从 CSV 目录读（按文件名识别类别）")
    ap.add_argument("--self-test", action="store_true", help="合成数据自检（无板无模型也可跑）")
    ap.add_argument("--no-baseline", action="store_true", help="不采空场基线")
    ap.add_argument("--write-baseline", action="store_true", help="把空场均值写入 amp_baseline_onsite.json")
    args = ap.parse_args()

    raw_dir = os.environ.get("WATCHMAN_RAW") or os.path.join(
        ROOT, "csi_firmware", "tools", "raw")
    os.makedirs(raw_dir, exist_ok=True)

    if args.self_test:
        import tempfile
        return self_test(tempfile.mkdtemp(prefix="wm_cal_"))

    # 后端（只用来抽 embedding；默认 onnx，Pi 无 torch 也能跑）
    from infer_backend import create_backend
    backend = create_backend(args.backend, threads=args.threads, verbose=True)

    t_load = time.time()
    if args.from_csv:
        data = from_csv_dir(args.from_csv, backend)
        amp_baseline = 9.15
        if data["baseline"]:
            pass
    else:
        data = capture_serial(args.port, args.baud, args.k, args.seconds,
                              do_baseline=not args.no_baseline)
        amp_baseline = 9.15
        if data["baseline"]:
            amp_baseline = float(np.mean([f.mean() for f in data["baseline"]]))
    print(f"[calib] 采集/读取耗时 {time.time() - t_load:.1f}s；抽 embedding…")

    t0 = time.time()
    X, y, segs, labels = build_dataset(data, backend)
    if len(X) == 0:
        print("[calib][error] 没有有效窗口：确认串口有 CSI 数据、段长 ≥2 秒")
        return 2
    classes = [CN9[i] for i in sorted(set(y.tolist()))]
    print(f"[calib] 样本 {len(X)} 窗 / {len(set(segs.tolist()))} 段 / {len(classes)} 类；开始训练…")
    tr, va = split_by_segment(y, segs)
    if len(tr) == 0 or len(va) == 0:
        print("[calib][warn] 段数不足，无法做段级留出；改用窗级切分（不严谨）")
        idx = np.arange(len(X)); np.random.default_rng(0).shuffle(idx)
        cut = max(1, int(len(idx) * 0.8)); tr, va = idx[:cut], idx[cut:]
    coef, b, mu, sd, tr_acc = train_head(X[tr], y[tr], n_class=len(CN9))
    p = _softmax(((X[va] - mu) / sd) @ coef.T + b)
    va_acc = float((p.argmax(1) == y[va]).mean())
    print(f"[calib] 训练完成 {time.time() - t0:.2f}s  train_acc={tr_acc:.3f} "
          f"holdout_acc={va_acc:.3f}  ({len(va)} 验证窗)")

    out = args.out or os.path.join(raw_dir, f"onsite_head_{_sanitize(args.room)}.npz")
    protocol = (f"Pi5 现场校准：{args.k}段/类×{args.seconds}s；"
                f"段级互斥 {len(set(segs[tr].tolist()))}/{len(set(segs[va].tolist()))} 段；"
                f"仅 {len(classes)} 类可用")
    save_head(out, coef, b, mu, sd, classes, va_acc, protocol,
              args.room, amp_baseline,
              len(set(segs.tolist())), len(X))
    chk = check_head(out)
    print(f"[calib] 已保存 {out}（{os.path.getsize(out) / 1024:.1f} KB）")
    print(f"[calib] 格式自检 {chk}")
    print(f"[calib] 使用：serial_live.py --backend auto --room-head {out}")
    print("[calib] 注意：这是现场标注校准（非零样本）；1 受试者/1 位置，跨位置需重采")
    if args.write_baseline:
        bp = os.path.join(raw_dir, "amp_baseline_onsite.json")
        with open(bp, "w", encoding="utf-8") as f:
            json.dump({"amp_mean": round(float(amp_baseline), 4),
                       "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                       "source": f"calibrate_on_pi({args.room})"}, f,
                      ensure_ascii=False, indent=2)
        print(f"[calib] 基线已写 {bp}")
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
