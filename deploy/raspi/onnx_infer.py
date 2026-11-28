# -*- coding: utf-8 -*-
r"""
onnx_infer.py —— 守望 · 纯 ONNX 推理后端（树莓派 / 无 torch 环境）

设计目标
  * 只依赖 numpy + onnxruntime（**绝不 import torch**）；
  * 与 `watchman_seed/seed_core.Watchman.predict(amp)` 的返回字段保持一致，
    供 `serial_live.py --backend onnx` 直接替换使用；
  * 现场校准头部（`onsite_head_super.npz`）用 numpy 矩阵乘推断：
        z = (embed - scaler_mean) / scaler_scale
        logits = z @ coef.T + intercept
        probs9 = softmax(logits)
    （onsite_head_super.npz 的实测约定；用 66 段 P03 现场数据复核 = 75.8%）

输入约定
  amp: [T, K] 原始幅度窗（T=200 帧 @100Hz、K=64，与训练 to_windows 一致）
  ONNX: raw/seednet_final.onnx（+ 同名 .onnx.data 必须同目录），
        输入名 csi [B,1,64,200]，输出 act_prob [B,9] / embed [B,128]

用法（Windows / Pi 通用，仅需 onnxruntime）：
  python onnx_infer.py --self-test
  python onnx_infer.py --csv raw/p2_walk_001.csv
  python onnx_infer.py --source serial --port /dev/ttyUSB0 --stride 3
  python onnx_infer.py --check          # 只检查模型加载与输出形状

被 serial_live.py 调用：
  from onnx_infer import OnnxWatchman
  wm = OnnxWatchman(onnx_path=".../seednet_final.onnx", head_path=".../onsite_head_super.npz")
  r = wm.predict(amp)        # 字段与 Watchman.predict 一致
"""
import os
import sys
import json
import time
import argparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def _find_raw():
    """按优先级找模型目录：环境变量 → 部署布局(tools/raw) → 仓库布局 → 本机默认。"""
    cands = [
        os.environ.get("WATCHMAN_RAW"),
        os.path.join(HERE, "raw"),                                        # 部署：<tools>/raw
        os.path.abspath(os.path.join(HERE, "..", "..", "csi_firmware", "tools", "raw")),
        os.path.abspath(os.path.join(HERE, "..", "..", "..", "csi_firmware", "tools", "raw")),
        r"F:\newwork\csi_firmware\tools\raw",
    ]
    for c in cands:
        if c and os.path.isdir(c) and (
                os.path.exists(os.path.join(c, "seednet_final.onnx"))
                or os.path.exists(os.path.join(c, "unified_model.onnx"))):
            return c
    for c in cands:
        if c and os.path.isdir(c):
            return c
    return os.path.join(HERE, "raw")


DEFAULT_RAW = _find_raw()
DEFAULT_ONNX = os.path.join(DEFAULT_RAW, "seednet_final.onnx")
DEFAULT_HEAD = os.path.join(DEFAULT_RAW, "onsite_head_super.npz")
DEFAULT_BASELINE = os.path.join(DEFAULT_RAW, "amp_baseline_onsite.json")

WIN = 200            # 训练窗口帧数
N_SUB = 64           # 模型输入子载波
DECIM = 2            # 200Hz -> 100Hz
PRESENCE_RATIO = 0.88
AMP_BASELINE_DEFAULT = 9.15

CN9 = ["无人", "行走", "跑步", "转身", "跳跃", "挥手", "蹲下", "跌倒", "坐着"]
FALL_CN = "跌倒"


# ----------------------------------------------------------------------------
# 与训练完全一致的预处理（纯 numpy，不依赖 unified_dataset / torch）
# ----------------------------------------------------------------------------
def csibench_norm(amp):
    """逐时刻子载波功率归一化：p = amp²; p / (Σp + eps)。与 unified_dataset.csibench_norm 一致。"""
    p = np.asarray(amp, dtype=np.float32) ** 2
    s = p.sum(axis=1, keepdims=True) + 1e-9
    return (p / s).astype(np.float32)


def pad_subcarriers(a, n_sub=N_SUB):
    """把最后一维补零/裁剪到 n_sub（支持 1D/2D）。"""
    a = np.asarray(a, dtype=np.float32)
    k = a.shape[-1]
    if k == n_sub:
        return a
    if k > n_sub:
        return a[..., :n_sub]
    pad_shape = a.shape[:-1] + (n_sub - k,)
    return np.concatenate([a, np.zeros(pad_shape, dtype=np.float32)], axis=-1)


def softmax(logits):
    z = np.asarray(logits, dtype=np.float32).reshape(-1)
    z = z - np.max(z)
    e = np.exp(z)
    return (e / (e.sum() + 1e-12)).astype(np.float32)


def coherence_score(amp, k=5, nsigma=3.0):
    """RuView 相干门（纯 numpy 版，与 riseednet_model.coherence_score 同算法）。"""
    x = np.asarray(amp, dtype=np.float32)
    if x.ndim != 2 or x.shape[0] <= k:
        return {"score": 0.0, "accept": False, "reason": "窗长不足",
                "outlier_ratio": None, "jump_ratio": None}
    from numpy.lib.stride_tricks import sliding_window_view
    med0 = np.median(x, axis=0, keepdims=True)
    mad0 = np.median(np.abs(x - med0), axis=0, keepdims=True) + 1e-9
    z = (x - med0) / (1.4826 * mad0)
    win = sliding_window_view(z, k, axis=0)
    med = np.median(win, axis=-1)
    mad = np.median(np.abs(win - med[..., None]), axis=-1)
    pad = (k - 1) // 2
    med = np.pad(med, ((pad, pad), (0, 0)))
    mad = np.pad(mad, ((pad, pad), (0, 0)))
    outliers = float((np.abs(z - med) > nsigma * (1.4826 * mad + 1e-6)).mean())
    d2 = np.abs(np.diff(z, n=2, axis=0))
    p50 = float(np.quantile(d2, 0.5) + 1e-9)
    jump = float(np.quantile(d2, 0.999) / p50)
    q_o = min(outliers / 0.25, 1.0)
    q_j = min(jump / 40.0, 1.0)
    score = float(0.5 * (1 - q_o) + 0.5 * (1 - q_j))
    return {"score": round(score, 4), "accept": bool(score >= 0.5),
            "outlier_ratio": round(outliers, 5), "jump_ratio": round(jump, 3)}


def _load_baseline(path, head_baseline=None):
    """空场幅度基线：现场基线 JSON → 产品基线 JSON → onsite head 记录 → 9.15。"""
    candidates = []
    if path:
        candidates.append(path)
    candidates += [
        os.path.join(DEFAULT_RAW, "amp_baseline_onsite.json"),
        os.path.join(DEFAULT_RAW, "amp_baseline.json"),
    ]
    for cand in candidates:
        if cand and os.path.exists(cand):
            try:
                with open(cand, encoding="utf-8") as f:
                    d = json.load(f)
                v = float(d.get("amp_mean", d.get("baseline", 0)))
                if v > 0:
                    return v, os.path.basename(cand)
            except Exception:
                pass
    if head_baseline is not None and float(head_baseline) > 0:
        return float(head_baseline), "onsite_head_super.npz"
    return AMP_BASELINE_DEFAULT, "default(9.15)"


# ----------------------------------------------------------------------------
# 推理后端：与 Watchman.predict 同字段
# ----------------------------------------------------------------------------
class OnnxWatchman:
    """纯 ONNX 推理（CPU），接口对齐 seed_core.Watchman。"""

    def __init__(self, onnx_path=None, head_path=None, baseline_json=None,
                 providers=("CPUExecutionProvider",), abstain_tau=0.34,
                 fall_watch=0.50, fall_confirm=0.80, verbose=True,
                 intra_op_num_threads=None):
        import onnxruntime as ort
        self.onnx_path = onnx_path or DEFAULT_ONNX
        self.head_path = head_path if head_path is not None else (
            DEFAULT_HEAD if os.path.exists(DEFAULT_HEAD) else None)
        self.baseline_json = baseline_json if baseline_json is not None else DEFAULT_BASELINE
        if not os.path.exists(self.onnx_path):
            raise FileNotFoundError(
                f"ONNX 模型不存在: {self.onnx_path}\n"
                f"  · 需要 seednet_final.onnx 与 seednet_final.onnx.data 两个文件在同一目录\n"
                f"  · 可从仓库 csi_firmware/tools/raw/ 拷贝")
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # Pi 5：4 线程 CPU 推理（环境变量优先，其次构造参数，默认 4）
        _th = intra_op_num_threads
        if _th is None:
            for _k in ("WATCHMAN_ORT_THREADS", "OMP_NUM_THREADS"):
                try:
                    _v = int(os.environ.get(_k, "0"))
                    if _v > 0:
                        _th = _v
                        break
                except ValueError:
                    pass
        self.threads = int(_th) if _th else 0
        if self.threads > 0:
            opts.intra_op_num_threads = self.threads
            opts.inter_op_num_threads = 1
        try:
            self.sess = ort.InferenceSession(self.onnx_path, sess_options=opts,
                                             providers=list(providers))
        except Exception as e:
            raise RuntimeError(
                f"ONNX 加载失败: {e}\n"
                f"  · 检查 .onnx.data 是否与 .onnx 同目录（{os.path.dirname(self.onnx_path)}）\n"
                f"  · 检查文件是否完整：{self.onnx_path}")
        ins = self.sess.get_inputs()
        outs = self.sess.get_outputs()
        self.input_name = ins[0].name
        self.output_names = [o.name for o in outs]
        for need in ("act_prob", "embed"):
            if need not in self.output_names:
                raise RuntimeError(f"ONNX 输出缺少 {need}，实际输出={self.output_names}")
        self.arch = "onnx"
        self.dev = "cpu"
        self.backend = "onnx"
        self.abstain_tau = float(abstain_tau)
        self.fall_watch = float(fall_watch)
        self.fall_confirm = float(fall_confirm)
        # 现场头
        self.head = None
        self.head_classes = CN9
        head_baseline = None
        if self.head_path and os.path.exists(self.head_path):
            z = np.load(self.head_path, allow_pickle=True)
            self.head = {
                "coef": np.asarray(z["coef"], np.float32),
                "intercept": np.asarray(z["intercept"], np.float32),
                "classes": [str(x) for x in z["classes"]],
                "mean": (np.asarray(z["scaler_mean"], np.float32)
                         if "scaler_mean" in z.files else None),
                "scale": (np.asarray(z["scaler_scale"], np.float32)
                          if "scaler_scale" in z.files else None),
            }
            self.head_classes = self.head["classes"]
            if "amp_baseline" in z.files:
                head_baseline = float(z["amp_baseline"])
            if verbose:
                acc = float(z["acc"]) if "acc" in z.files else float("nan")
                print(f"[onnx] 现场头已加载: {os.path.basename(self.head_path)} "
                      f"(classes={len(self.head_classes)}, acc={acc:.3f})")
        self.baseline, self.baseline_src = _load_baseline(self.baseline_json, head_baseline)
        if verbose:
            print(f"[onnx] 模型={os.path.basename(self.onnx_path)} "
                  f"输入={self.input_name}{ins[0].shape} 输出={self.output_names}")
            print(f"[onnx] 基线 amp_mean={self.baseline:.3f}（来源 {self.baseline_src}）")

    # -------- 头部推断：logits = embed @ coef.T + intercept --------
    def _head_probs(self, embed):
        e = np.asarray(embed, np.float32).reshape(1, -1)
        m, s = self.head.get("mean"), self.head.get("scale")
        if m is not None and s is not None and m.size == e.shape[1]:
            e = (e - m[None, :]) / (s[None, :] + 1e-9)   # 现场头约定的标准化
        logits = e @ self.head["coef"].T + self.head["intercept"][None, :]
        p = softmax(logits[0])
        out = np.zeros(len(CN9), np.float32)
        for i, name in enumerate(self.head["classes"]):
            if name in CN9 and i < len(p):
                out[CN9.index(name)] = p[i]
        s = out.sum()
        return out / s if s > 0 else np.full(len(CN9), 1.0 / len(CN9), np.float32)

    def raw_outputs(self, amp):
        """返回 (act_prob[9], embed[128])；amp=[T,K] 原始幅度。"""
        a = np.asarray(amp, dtype=np.float32)
        if a.ndim == 1:
            a = a[None, :]
        if a.shape[0] < WIN:
            # 不足一窗：在时间轴前面复制首帧补齐（部署时通常不会发生）
            pad = WIN - a.shape[0]
            a = np.concatenate([np.repeat(a[:1], pad, axis=0), a], axis=0)
        if a.shape[0] > WIN:
            a = a[-WIN:]
        a = pad_subcarriers(a)
        x = csibench_norm(a)                       # [WIN, 64]
        tensor = np.ascontiguousarray(x.T[None, None, :, :])   # [1,1,64,200]
        outs = self.sess.run(self.output_names, {self.input_name: tensor})
        return np.asarray(outs[0], np.float32)[0], np.asarray(outs[1], np.float32)[0]

    def embed(self, amp):
        """[128] 嵌入（现场校准训练线性头用）。"""
        return np.asarray(self.raw_outputs(amp)[1], np.float32)

    def predict(self, amp):
        act_prob, embed = self.raw_outputs(amp)
        model_probs = np.asarray(act_prob, np.float32).reshape(-1)
        probs = self._head_probs(embed) if self.head is not None else model_probs
        probs = np.asarray(probs, np.float32).reshape(-1)
        if probs.size != len(CN9):
            probs = np.resize(probs, len(CN9))
        idx = int(np.argmax(probs))
        conf = float(probs[idx])
        activity = CN9[idx]
        abstain = bool(conf < self.abstain_tau)

        a = np.asarray(amp, dtype=np.float32)
        if a.ndim == 1:
            a = a[None, :]
        amp_mean = float(a.mean())
        ratio = float(amp_mean / (self.baseline + 1e-9))
        presence = bool(ratio < PRESENCE_RATIO)

        fall_p = float(probs[CN9.index(FALL_CN)])
        if fall_p >= self.fall_confirm:
            fall_state = "CONFIRMED"
        elif fall_p >= self.fall_watch:
            fall_state = "WATCH"
        else:
            fall_state = "NONE"
        fall_alarm = fall_state != "NONE"

        probs9 = {CN9[i]: round(float(probs[i]), 6) for i in range(len(CN9))}
        return {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "presence": presence, "amp_mean": round(amp_mean, 4),
            "ratio": round(ratio, 4),
            "activity": activity, "conf": round(conf, 4),
            "probs": probs9, "probs9": probs9,
            "embedding": [round(float(v), 6) for v in np.asarray(embed).reshape(-1)],
            "coherence": coherence_score(a),
            "drift": None, "abstain": abstain,
            "final_activity": activity,
            "cross_activity": activity, "cross_conf": round(conf, 4),
            "agreement": True,
            "fall_alarm": fall_alarm, "fall_state": fall_state,
            "fall_alarm_confirmed": fall_state == "CONFIRMED",
            "route": "onnx_single", "backend": "onnx",
            "model": os.path.basename(self.onnx_path),
            "votes": [{"model": os.path.basename(self.onnx_path),
                       "class": activity, "conf": round(conf, 4)}],
        }


# ----------------------------------------------------------------------------
# CSV / 串口读取（不依赖 pandas）
# ----------------------------------------------------------------------------
def amp_from_csv(path, max_frames=WIN):
    """读 132 列 I/Q CSV（4 元数据 + 2×n_sub），返回 [T, n_sub] 幅度（末 max_frames 帧）。"""
    import csv
    rows = []
    with open(path, newline="", encoding="utf-8", errors="ignore") as f:
        rd = csv.reader(f)
        for row in rd:
            if len(row) < 5:
                continue
            try:
                vals = np.asarray(row[4:], dtype=np.float32)
            except ValueError:
                continue
            if vals.size % 2 != 0:
                vals = vals[:-1]
            if vals.size < 2:
                continue
            rows.append(vals)
            if len(rows) > 200000:
                break
    if not rows:
        raise ValueError(f"CSV 没有可用数据行: {path}")
    n = max(len(r) // 2 for r in rows)
    iq = np.zeros((len(rows), 2 * n), np.float32)
    for i, r in enumerate(rows):
        k = min(r.size, 2 * n)
        iq[i, :k] = r[:k]
    imag, real = iq[:, 0::2], iq[:, 1::2]
    amp = np.sqrt(real ** 2 + imag ** 2).astype(np.float32)
    return amp[-max_frames:]


def parse_csi_line(text):
    """解析固件行 `CSI,<rssi>,<len>,<hex>` → (rssi, int8 数组) 或 None。"""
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


def iq_to_amp(iq):
    a = np.asarray(iq, dtype=np.float32)
    if a.size % 2:
        a = a[:-1]
    a = a.reshape(-1, 2)
    imag, real = a[:, 0], a[:, 1]
    return np.sqrt(real ** 2 + imag ** 2)


def serial_loop(wm, port, baud, stride):
    import serial
    ser = serial.Serial(port, baud, timeout=0.2)
    ser.setRTS(False); ser.setDTR(False)
    time.sleep(0.1); ser.reset_input_buffer()
    need = WIN * DECIM
    buf = b""
    frames = []
    n = 0
    print(f"[onnx] 串口 {port}@{baud} 已打开；{need} 原始帧 → 2× 块平均 → {WIN} 帧 @100Hz")
    try:
        while True:
            chunk = ser.read(8192)
            if chunk:
                buf += chunk
                if len(buf) > 65536:
                    buf = buf[-4096:]
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                text = line.decode("utf-8", errors="ignore").strip()
                if not text:
                    continue
                parsed = parse_csi_line(text)
                if parsed is None:
                    continue
                _r, iq = parsed
                amp = pad_subcarriers(iq_to_amp(iq))
                if amp.size != N_SUB:
                    continue
                frames.append(amp)
                if len(frames) > need:
                    frames = frames[-need:]
                n += 1
                if len(frames) == need and n % max(1, int(stride)) == 0:
                    a = np.stack(frames)
                    a = a[: (a.shape[0] // DECIM) * DECIM]
                    win = a.reshape(-1, DECIM, N_SUB).mean(axis=1)
                    r = wm.predict(win)
                    print(json.dumps({k: r[k] for k in
                                      ("ts", "presence", "final_activity", "conf",
                                       "fall_state", "ratio", "route")},
                                     ensure_ascii=False))
    except KeyboardInterrupt:
        print("\n[onnx] 结束")
    finally:
        ser.close()


# ----------------------------------------------------------------------------
def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="守望 · 纯 ONNX 推理（无 torch）")
    ap.add_argument("--onnx", default=DEFAULT_ONNX)
    ap.add_argument("--head", default=None, help="现场头 npz（默认 raw/onsite_head_super.npz）")
    ap.add_argument("--baseline", default=None, help="空场基线 JSON（默认 raw/amp_baseline_onsite.json）")
    ap.add_argument("--csv", default=None, help="用 CSV 跑一次推理（验收/排错）")
    ap.add_argument("--source", choices=["none", "serial"], default="none")
    ap.add_argument("--port", default="/dev/ttyUSB0")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--check", action="store_true", help="只检查模型加载与输出形状")
    ap.add_argument("--self-test", action="store_true", help="合成窗 + CSV（如有）自检")
    ap.add_argument("--json", action="store_true", help="只输出 JSON 结果")
    args = ap.parse_args()

    wm = OnnxWatchman(onnx_path=args.onnx, head_path=args.head,
                      baseline_json=args.baseline, verbose=not args.json)
    if args.check:
        print(f"[check] 输入={wm.input_name} 输出={wm.output_names} "
              f"providers={wm.sess.get_providers()} torch_loaded={'torch' in sys.modules}")
        return 0

    results = []
    rng = np.random.default_rng(0)
    synth = (6.5 + rng.normal(0, 0.15, (WIN, N_SUB))).astype(np.float32)
    results.append(("synthetic", wm.predict(synth)))
    if args.csv:
        amp = amp_from_csv(args.csv)
        results.append((os.path.basename(args.csv), wm.predict(amp)))
    if args.self_test and not args.csv:
        # 找一个样例 CSV（优先 P2 行走）
        cand = os.path.join(DEFAULT_RAW, "p2_walk_001.csv")
        if os.path.exists(cand):
            results.append((os.path.basename(cand), wm.predict(amp_from_csv(cand))))
    if args.source == "serial":
        serial_loop(wm, args.port, args.baud, args.stride)
        return 0

    out = []
    for name, r in results:
        top = sorted(r["probs9"].items(), key=lambda kv: -kv[1])[:3]
        item = {"input": name, "activity": r["final_activity"], "conf": r["conf"],
                "presence": r["presence"], "ratio": r["ratio"],
                "fall_state": r["fall_state"], "probs9_top3": top,
                "route": r["route"], "model": r["model"],
                "torch_loaded": "torch" in sys.modules,
                "providers": wm.sess.get_providers()}
        out.append(item)
        if args.json:
            print(json.dumps(item, ensure_ascii=False))
        else:
            print(f"[{name}] activity={item['activity']}({item['conf']:.3f}) "
                  f"presence={item['presence']} ratio={item['ratio']:.3f} "
                  f"fall={item['fall_state']}")
            print("  probs9 top3: " + ", ".join(f"{k}={v:.3f}" for k, v in top))
            print(f"  route={item['route']} model={item['model']} "
                  f"torch_loaded={item['torch_loaded']} providers={item['providers']}")
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
