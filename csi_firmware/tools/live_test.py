# -*- coding: utf-8 -*-
r"""
守望-Net PRO 实时测试 GUI

加载 raw/pro_v1.pth，用实时 CSI 做 9 类识别

技术要点：
  · 模型输入 [1, 64子载波, 200帧]，有效采样率 100 Hz
  · 实时数据 ~200 Hz → 隔一帧取一帧（降采样 ÷2）
  · 每 0.5 秒预测一次，显示 Top-3

用法:
    python live_test.py
    python live_test.py --port COM12 --model raw/pro_v1.pth
"""
import sys
import os
import time
import threading
import argparse
from collections import deque

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import tkinter as tk
import torch
import serial

from csi_io import parse_csi_line
from unified_dataset import UNIFIED_CN, csibench_norm, N_SUB, WIN
from shouwangnet_v3 import ShouWangNetV3

# ---------------- 配色 ----------------
BG = "#0F1419"
CARD = "#1A2332"
CARD2 = "#232F42"
GREEN = "#2ECC71"
ORANGE = "#E67E22"
RED = "#E74C3C"
TEXT = "#ECF0F1"
DIM = "#7F8C8D"
ACCENT = "#3498DB"
COLORS = ["#7F8C8D", "#3498DB", "#9B59B6", "#1ABC9C",
          "#F39C12", "#E67E22", "#2ECC71", "#E74C3C", "#34495E"]

# ---- 自适应采样率 ----
# 模型要 200 帧 @ 100 Hz 有效 = 2.0 秒
# 实际采样率可能不是 200 Hz，所以要按「时间长度」取窗再重采样
TARGET_HZ = 100.0        # 模型期望的有效采样率
TARGET_LEN = 2.0         # 窗口时长（秒）
NEED_S = TARGET_LEN * 1.35   # 多取 35% 余量，用于测量实际采样率
PRED_INTERVAL = 0.5

# ---- 幅度闸门（物理存在检测，P1 验证 96.3%）----
AMP_BASELINE_PATH = r"F:\newwork\csi_firmware\tools\raw\amp_baseline.json"
AMP_BASELINE_DEFAULT = 9.35    # P1 空房间实测基线
RATIO_EMPTY = 0.88             # 比值 >= 0.88 → 无人

# 跌倒类使用更高的置信度门槛（养老场景：误报代价 >> 漏报）
# 实测：阈值 0.75 时 P1 精确率 95%、P2 精确率 100%
FALL_THRESHOLD = 0.75


def resample_to(A, t, n_out, dur):
    """把幅度矩阵按时间重采样到 n_out 个点，覆盖 dur 秒"""
    if A.shape[0] < 2:
        return A
    t0 = t[-1] - dur
    grid = np.linspace(t0, t[-1], n_out)
    out = np.empty((n_out, A.shape[1]), dtype=np.float32)
    for k in range(A.shape[1]):
        out[:, k] = np.interp(grid, t, A[:, k])
    return out


class Reader(threading.Thread):
    def __init__(self, port, baud, buf, stats, stop):
        super().__init__(daemon=True)
        self.port, self.baud = port, baud
        self.buf, self.stats, self.stop_flag = buf, stats, stop
        self.error = None

    def run(self):
        try:
            ser = serial.Serial(self.port, self.baud, timeout=0.2)
            ser.setRTS(False)
            ser.setDTR(False)
        except Exception as e:
            self.error = str(e)
            return
        while not self.stop_flag.is_set():
            try:
                line = ser.readline().decode("utf-8", errors="ignore").strip()
            except Exception as e:
                self.error = str(e)
                break
            if not line:
                continue
            p = parse_csi_line(line)
            if p is None:
                continue
            rssi, iq = p
            if iq.size < 4:
                continue
            self.stats["n"] += 1
            self.buf.append((time.time(), rssi, iq))
            self.stats["rssi"] = rssi
        try:
            ser.close()
        except Exception:
            pass


class LiveTest:
    def __init__(self, root, args):
        self.root = root
        self.args = args
        self.buf = deque(maxlen=1200)
        self.stats = {"n": 0, "rssi": 0}
        self.stop_flag = threading.Event()

        self.model = None
        self.nets = []
        # 加载幅度基线
        import json as _json
        self.amp_ratio = 1.0
        self.fall_suppressed = False
        self.hist = []          # 最近若干次判定，用于时间平滑
        self.HIST_N = 5
        self.amp_base = AMP_BASELINE_DEFAULT
        self.amp_base_src = 'P1默认'
        try:
            if _os.path.exists(AMP_BASELINE_PATH):
                with open(AMP_BASELINE_PATH, encoding='utf-8') as fp:
                    _bl = _json.load(fp)
                self.amp_base = float(_bl['amp_mean'])
                self.amp_base_src = _bl.get('ts', '现场')
        except Exception:
            pass
        self.labels = UNIFIED_CN
        self.probs = np.zeros(len(self.labels))
        self.top = []
        self.last_pred = 0.0
        self.n_pred = 0

        self._build_ui()
        self._load_model()

        self.reader = Reader(args.port, args.baud, self.buf,
                             self.stats, self.stop_flag)
        self.reader.start()
        self.root.after(100, self.tick)

    # ---------------- UI ----------------
    def _build_ui(self):
        r = self.root
        r.title("守望 · 实时识别测试（守望-Net PRO）")
        r.geometry("1180x700")
        r.configure(bg=BG)
        r.minsize(1000, 640)

        top = tk.Frame(r, bg=CARD, height=52)
        top.pack(fill="x")
        top.pack_propagate(False)
        tk.Label(top, text="守望 · 实时识别测试", bg=CARD, fg=ACCENT,
                 font=("微软雅黑", 16, "bold")).pack(side="left", padx=18)
        self.lbl_link = tk.Label(top, text="● 连接中…", bg=CARD, fg=ORANGE,
                                 font=("Consolas", 11))
        self.lbl_link.pack(side="right", padx=18)
        self.lbl_model = tk.Label(top, text="模型 —", bg=CARD, fg=DIM,
                                  font=("Consolas", 10))
        self.lbl_model.pack(side="right", padx=14)

        body = tk.Frame(r, bg=BG)
        body.pack(fill="both", expand=True, padx=12, pady=10)

        # ---- 左：大判定 ----
        left = tk.Frame(body, bg=CARD, width=380)
        left.pack(side="left", fill="y", padx=(0, 10))
        left.pack_propagate(False)

        tk.Label(left, text="识别结果", bg=CARD, fg=DIM,
                 font=("微软雅黑", 10)).pack(anchor="w", padx=16, pady=(12, 2))
        self.lbl_class = tk.Label(left, text="等待数据", bg=CARD, fg=TEXT,
                                  font=("微软雅黑", 38, "bold"))
        self.lbl_class.pack(pady=(4, 2))
        self.lbl_prob = tk.Label(left, text="", bg=CARD, fg=GREEN,
                                 font=("Consolas", 22, "bold"))
        self.lbl_prob.pack()

        self.cvs_bar = tk.Canvas(left, height=12, bg=CARD2,
                                 highlightthickness=0)
        self.cvs_bar.pack(fill="x", padx=16, pady=(8, 14))

        tk.Label(left, text="实时状态", bg=CARD, fg=DIM,
                 font=("微软雅黑", 10)).pack(anchor="w", padx=16, pady=(4, 2))
        self.lbl_stat = tk.Label(left, text="", bg=CARD, fg=TEXT,
                                 justify="left", anchor="nw",
                                 font=("Consolas", 11))
        self.lbl_stat.pack(fill="x", padx=16)

        self.lbl_hint = tk.Label(left, text="", bg=CARD, fg=ORANGE,
                                 wraplength=340, justify="left",
                                 font=("微软雅黑", 9))
        self.lbl_hint.pack(fill="x", padx=16, pady=(10, 12))

        # ---- 右：Top-K 概率 + 波形 ----
        right = tk.Frame(body, bg=BG)
        right.pack(side="left", fill="both", expand=True)

        c1 = tk.Frame(right, bg=CARD)
        c1.pack(fill="both", expand=True, pady=(0, 10))
        tk.Label(c1, text="九类概率", bg=CARD, fg=DIM,
                 font=("微软雅黑", 10)).pack(anchor="w", padx=14, pady=(10, 4))
        self.cvs_prob = tk.Canvas(c1, bg=CARD, highlightthickness=0)
        self.cvs_prob.pack(fill="both", expand=True, padx=14, pady=(0, 12))

        c2 = tk.Frame(right, bg=CARD, height=210)
        c2.pack(fill="x")
        c2.pack_propagate(False)
        tk.Label(c2, text="CSI 幅度（最近 6 秒）", bg=CARD, fg=DIM,
                 font=("微软雅黑", 10)).pack(anchor="w", padx=14, pady=(8, 2))
        self.cvs_wave = tk.Canvas(c2, bg=CARD, highlightthickness=0)
        self.cvs_wave.pack(fill="both", expand=True, padx=14, pady=(0, 10))

    # ---------------- 模型（几何平均集成）----------------
    def _load_model(self):
        from shouwangnet_v4 import ShouWangNetV4
        # 默认只用 CNN（现场校准过，空房间识别正确）
        # 加 --ensemble 才启用四模型集成
        import os as _os
        # 优先级：v3 校准 > v3 > v1 校准 > v1
        for _c in ("raw/cnn_v3_cal.pth", "raw/cnn_v3.pth",
                   "raw/cnn_v1_cal.pth", "raw/cnn_v1.pth"):
            if _os.path.exists(_c):
                cnn_path = _c
                break
        else:
            cnn_path = "raw/cnn_v1.pth"
        if self.args.ensemble:
            cands = [(cnn_path, "cnn"),
                     ("raw/pro_v1.pth", "v3"),
                     ("raw/pro_v2b.pth", "v3"),
                     ("raw/pro_v3.pth", "v4")]
        else:
            cands = [(cnn_path, "cnn")]
        nets = []
        for path, arch in cands:
            if not os.path.exists(path):
                continue
            try:
                ck = torch.load(path, map_location="cpu", weights_only=False)
                if arch == "v3":
                    net = ShouWangNetV3(n_sub=N_SUB, window=WIN,
                                        n_class=len(self.labels),
                                        n_domain=9, use_domain_head=True)
                elif arch == "cnn":
                    from cnn_model import CSICNN
                    net = CSICNN(n_sub=N_SUB, window=WIN,
                                 n_class=len(self.labels))
                else:
                    net = ShouWangNetV4(n_sub=N_SUB, window=WIN,
                                        n_class=len(self.labels))
                net.load_state_dict(ck["state"])
                net.eval()
                nets.append((net, float(ck.get("temperature", 1.0)),
                             os.path.basename(path)))
                print(f"✅ 已加载 {path} (T={ck.get('temperature', 1.0):.2f})")
            except Exception as e:
                print(f"❌ {path} 加载失败: {e}")
        if not nets:
            self.lbl_model.config(text="模型全部加载失败", fg=RED)
            return
        self.nets = nets
        self.model = nets
        tot = sum(sum(q.numel() for q in n.parameters()) for n, _, _ in nets)
        self.lbl_model.config(
            text=f"{len(nets)} 模型 · {tot:,} 参数 · 拒识 {self.args.reject:.1f}",
            fg=GREEN)

    # ---------------- 主循环 ----------------
    def tick(self):
        try:
            self._update()
        except Exception as e:
            print(f"tick err: {e}")
        self.root.after(80, self.tick)

    def _update(self):
        now = time.time()
        n = self.stats["n"]

        # 采样率
        fps = 0.0
        if len(self.buf) >= 50:
            arr = list(self.buf)[-100:]
            dt = arr[-1][0] - arr[0][0]
            fps = (len(arr) - 1) / dt if dt > 0 else 0

        # 链路状态
        if self.reader.error:
            self.lbl_link.config(text="● 串口错误", fg=RED)
        elif len(self.buf) < 50:
            self.lbl_link.config(text="● 等待数据…", fg=ORANGE)
        else:
            self.lbl_link.config(text=f"● {fps:.0f} Hz", fg=GREEN)

        self.lbl_stat.config(
            text=f"采样率   {fps:6.1f} Hz\n"
                 f"RSSI     {self.stats['rssi']:6d} dBm\n"
                 f"累计帧   {n:6d}\n"
                 f"预测次数 {self.n_pred:6d}")

        # 预测
        if (self.model is not None and len(self.buf) >= 60
                and now - self.last_pred >= PRED_INTERVAL):
            self.last_pred = now
            self._predict()

        self._draw_prob()
        self._draw_wave()

    def _predict(self):
        # 按「时间长度」取窗，不按固定帧数 —— 采样率变了也能用
        arr = list(self.buf)
        if len(arr) < 50:
            return
        ts_all = np.array([a[0] for a in arr])
        t_end = ts_all[-1]
        sel = ts_all >= (t_end - TARGET_LEN * 1.6)
        arr = [a for a, k in zip(arr, sel) if k]
        if len(arr) < 20:
            return
        amp, tt = [], []
        for t, rssi, iq in arr:
            a = iq.astype(np.float32).reshape(-1, 2)
            amp.append(np.sqrt(a[:, 0] ** 2 + a[:, 1] ** 2))
            tt.append(t)
        A = np.stack(amp)
        tt = np.array(tt)
        if A.shape[1] < N_SUB:
            return
        A = A[:, :N_SUB]
        # 重采样到「2 秒 / 200 点」= 100 Hz 有效采样率
        A = resample_to(A, tt, WIN, TARGET_LEN)
        x = csibench_norm(A)
        t = torch.from_numpy(x.astype(np.float32))
        t = t.unsqueeze(0).permute(0, 2, 1)      # [1, K, T]

        with torch.no_grad():
            ps = []
            for net, T, _ in self.nets:
                lo = net(t)["act"] / T
                ps.append(torch.softmax(lo, dim=1)[0].numpy())
            # 算术平均集成（实测 77.3% 最优）
            prob = ps[0] if len(ps) == 1 else np.mean(np.stack(ps), axis=0)
        # ---- 幅度闸门：先用物理量判有人/无人 ----
        amp_ratio = float(A.mean()) / max(self.amp_base, 1e-6)
        self.amp_ratio = amp_ratio
        if amp_ratio >= RATIO_EMPTY:
            # 物理上判定无人，忽略 CNN 输出
            self.probs = np.zeros(len(self.labels))
            self.probs[0] = 1.0
            self.n_pred += 1
            self.hist.append(("无人", 1.0))
            self.hist = self.hist[-self.HIST_N:]
            self.lbl_class.config(text="无人", fg="#2ECC71")
            self.lbl_prob.config(
                text=f"幅度比 {amp_ratio:.2f}", fg="#2ECC71")
            self.lbl_hint.config(text="")
            w = max(10, self.cvs_bar.winfo_width())
            self.cvs_bar.delete("all")
            self.cvs_bar.create_rectangle(0, 0, w, 12,
                                          fill="#2ECC71", outline="")
            return

        self.probs = prob
        self.n_pred += 1

        i = int(prob.argmax())
        conf = float(prob[i])
        thr = self.args.reject

        # ---- 跌倒类专用高门槛 ----
        FALL_IDX = self.labels.index("跌倒") if "跌倒" in self.labels else -1
        if i == FALL_IDX and conf < FALL_THRESHOLD:
            # 不达标的跌倒预测 → 退到次高非跌倒类
            p2 = prob.copy(); p2[FALL_IDX] = -1.0
            j = int(p2.argmax())
            i, conf = j, float(p2[j])
            self.fall_suppressed = True
        else:
            self.fall_suppressed = False
        # ---- 拒识：置信度不足时输出"不确定" ----
        if conf < thr:
            self.lbl_class.config(text="有人", fg=ORANGE)
            self.lbl_prob.config(
                text=f"动作不明({conf*100:.0f}%) 幅度比{amp_ratio:.2f}",
                fg=ORANGE)
            self.lbl_hint.config(
                text="⚠ 置信度不足，已拒识\n"
                     "可能原因：\n"
                     "· 人不在 Fresnel 区（离板连线 >25cm）\n"
                     "· 当前环境与训练位置差异大\n"
                     "· 动作处于两类之间（如快走 vs 小跑）")
        else:
            cnn_cls = self.labels[i]
            # 闸门已确认有人，CNN 若判「无人」则否决
            if cnn_cls == "无人":
                self.lbl_class.config(text="有人", fg=ORANGE)
                self.lbl_prob.config(
                    text=f"幅度比{amp_ratio:.2f} · 动作不明", fg=ORANGE)
                self.lbl_hint.config(
                    text="闸门确认有人，但动作识别不确定\n"
                         "建议采集当前位置动作数据微调")
            else:
                self.lbl_class.config(text=cnn_cls, fg=TEXT)
                self.lbl_prob.config(
                    text=f"{conf*100:.1f}% 幅度比{amp_ratio:.2f}",
                    fg=GREEN if conf > 0.8 else ORANGE)
                self.lbl_hint.config(text="")
        # 进度条
        w = max(10, self.cvs_bar.winfo_width())
        self.cvs_bar.delete("all")
        self.cvs_bar.create_rectangle(0, 0, int(w * conf), 12,
                                      fill=COLORS[i % len(COLORS)],
                                      outline="")

        hint = ""
        if prob[i] < 0.3:
            hint = ("⚠ 置信度低。可能原因：\n"
                    "· 人不在 Fresnel 区（离板连线 > 25cm）\n"
                    "· 当前环境与训练位置不同（模型只见过 P1 高度）")
        self.lbl_hint.config(text=hint)

    def _draw_prob(self):
        w = self.cvs_prob.winfo_width()
        h = self.cvs_prob.winfo_height()
        if w < 50 or h < 50:
            return
        self.cvs_prob.delete("all")
        n = len(self.labels)
        bar_h = max(12, h // n - 6)
        mx = 1.0
        top_i = int(self.probs.argmax()) if self.probs.any() else -1
        for i in range(n):
            y = 4 + i * (bar_h + 6)
            v = float(self.probs[i]) if self.probs.any() else 0.0
            self.cvs_prob.create_text(4, y + bar_h // 2, anchor="w",
                                      text=self.labels[i], fill=TEXT,
                                      font=("微软雅黑", 10))
            x0 = 70
            bw = int((w - 140) * v / mx)
            if bw > 0:
                col = COLORS[i % len(COLORS)] if i != top_i else GREEN
                self.cvs_prob.create_rectangle(x0, y, x0 + bw, y + bar_h,
                                               fill=col, outline="")
            self.cvs_prob.create_text(w - 64, y + bar_h // 2, anchor="w",
                                      text=f"{v*100:5.1f}%",
                                      fill=TEXT if i == top_i else DIM,
                                      font=("Consolas", 10))

    def _draw_wave(self):
        w = self.cvs_wave.winfo_width()
        h = self.cvs_wave.winfo_height()
        if w < 50 or h < 50 or len(self.buf) < 50:
            return
        self.cvs_wave.delete("all")
        arr = list(self.buf)[-600:]
        vals = []
        for ts, rssi, iq in arr:
            a = iq.astype(np.float32).reshape(-1, 2)
            vals.append(float(np.sqrt(a[:, 0] ** 2 + a[:, 1] ** 2).mean()))
        if not vals:
            return
        v = np.array(vals)
        vmin, vmax = float(v.min()), float(v.max())
        rng = max(vmax - vmin, 1e-3)
        pts = []
        for i, y in enumerate(v):
            px = int(i / max(1, len(v) - 1) * (w - 8)) + 4
            py = int((1 - (y - vmin) / rng) * (h - 24)) + 8
            pts += [px, py]
        if len(pts) >= 4:
            self.cvs_wave.create_line(*pts, fill=ACCENT, width=1)
        self.cvs_wave.create_text(6, h - 8, anchor="w",
                                  text=f"{vmin:.1f} ~ {vmax:.1f}",
                                  fill=DIM, font=("Consolas", 9))

    def close(self):
        self.stop_flag.set()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM12")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--model", default="raw/pro_v1.pth")
    ap.add_argument("--reject", type=float, default=0.60)
    ap.add_argument("--ensemble", action="store_true")
    args = ap.parse_args()

    root = tk.Tk()
    app = LiveTest(root, args)

    def on_close():
        app.close()
        time.sleep(0.2)
        root.destroy()
    root.protocol("WM_DELETE_WINDOW", on_close)
    root.mainloop()


if __name__ == "__main__":
    main()
