# -*- coding: utf-8 -*-
r"""
守望 · 实时人体状态看板 v2（含人形图示）

布局:
    ┌──────────────────────────────────────────────────────────┐
    │ 守望 · 实时人体感知            ● 203Hz  -45dBm           │
    ├──────────┬──────────────┬────────────────────────────────┤
    │ 占用状态  │              │  实时信号波形                  │
    │  有人    │   人形图示    │                                │
    │          │  （会动）     ├────────────────────────────────┤
    │ 当前动作  │              │  各类别概率                    │
    │  走动    │              │                                │
    │ 指标...  │              │                                │
    └──────────┴──────────────┴────────────────────────────────┘

用法:
    python dashboard.py                        # 无模型：存在检测 + 人形随活动摆动
    python dashboard.py --model raw/demo_model.pkl
"""
import argparse
import os
import pickle
import sys
import threading
import time
from collections import Counter, deque

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import warnings
warnings.filterwarnings("ignore")

import numpy as np

import tkinter as tk
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib import rcParams

rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
rcParams["axes.unicode_minus"] = False

import serial
from csi_io import parse_csi_line
from train_demo import feats
from figure import HumanFigure

BG = "#0F1419"
CARD = "#1A2332"
CARD2 = "#232F42"
BLUE = "#2E5C8A"
GREEN = "#2ECC71"
ORANGE = "#E67E22"
RED = "#E74C3C"
TEXT = "#ECF0F1"
DIM = "#7F8C8D"
ACCENT = "#3498DB"
TEAL = "#1ABC9C"


class CSIReader(threading.Thread):
    def __init__(self, port, baud, buf, stats, stop):
        super().__init__(daemon=True)
        self.port = port
        self.baud = baud
        self.buf = buf
        self.stats = stats
        self.stop_flag = stop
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
            self.stats["lines"] += 1
            parsed = parse_csi_line(line)
            if parsed is None:
                continue
            rssi, iq = parsed
            if iq.size < 4:
                continue
            a = iq.astype(np.float32).reshape(-1, 2)
            imag, real = a[:, 0], a[:, 1]
            amp = np.sqrt(real ** 2 + imag ** 2)
            ph = np.arctan2(imag, real)
            self.buf.append((time.time(), rssi, amp, ph))
            self.stats["frames"] += 1
            self.stats["rssi"] = rssi
        try:
            ser.close()
        except Exception:
            pass


class Dashboard:
    def __init__(self, root, args):
        self.root = root
        self.args = args
        self.fs_nominal = 200.0
        self.win_sec = 0.6          # 短窗口：0.6 秒，响应快
        self.need = int(self.fs_nominal * self.win_sec)
        self.pred_interval = 0.2    # 每秒判 5 次
        self.hold_sec = 2.0         # 触发后保持 2 秒，避免闪烁
        self._hold_until = 0.0

        self.buf = deque(maxlen=self.need * 4)
        self.stats = {"lines": 0, "frames": 0, "rssi": 0}
        self.stop_flag = threading.Event()
        self.t0 = time.time()

        self.hist = deque(maxlen=3)
        self.last_pred = 0.0
        self.cur_label = "—"
        self.cur_conf = 0.0
        self.proba = None
        self.present = None
        self.people = 0
        self.motion = 0.0
        self.std_now = 0.0
        self.dif_now = 0.0
        self.base_std = None      # 自适应基线（幅度标准差）
        self.base_dif = None      # 自适应基线（帧间变化）
        self.thr_std = 1.5
        self.thr_dif = 0.8
        # 用 2 分钟历史的 10% 分位当"最安静水平"，比 EMA 稳得多
        # （EMA 会被活跃期抬上去，导致阈值永远够不到 —— 之前的 bug）
        self.std_hist = deque(maxlen=240)
        self.dif_hist = deque(maxlen=240)
        # 电平漂移：人体存在会改变平均幅度（实测 6.94 → 8.03，+16%）
        self.amp_hist = deque(maxlen=240)   # 约 2 分钟的幅度均值历史
        self.mean_amp = 0.0
        self.base_amp = None
        self.level_shift = 0.0
        self.thr_shift = 0.08               # 8% 偏移即认为有人
        self.score = 1.0                    # 综合灵敏度分数
        # 空房间校准基准（由 calibrate.py 生成）
        self.calib = None
        if os.path.exists("raw/baseline_empty.json"):
            try:
                import json as _json
                with open("raw/baseline_empty.json", encoding="utf-8") as fh:
                    self.calib = _json.load(fh)
                print("已加载空房间基准 raw/baseline_empty.json")
            except Exception as e:
                print(f"基准加载失败: {e}")
        self._fps = 0.0
        self._rssi = 0
        self._last_anim = time.time()
        # 相干门：信号质量不够时不输出判断，避免误报
        self.rssi_hist = deque(maxlen=80)
        self.q_ok = True
        self.q_reason = "ok"

        self.clf = None
        self.labels = []
        self.CN = {}
        if args.model and os.path.exists(args.model):
            try:
                with open(args.model, "rb") as fh:
                    M = pickle.load(fh)
                self.clf = M["model"]
                self.labels = M["labels"]
                self.CN = M.get("cn", {})
                self.fs_nominal = M.get("fs", 200.0)
                self.need = int(self.fs_nominal * self.win_sec)
            except Exception as e:
                print(f"模型加载失败: {e}")

        self._build_ui()

        self.fig1 = HumanFigure(self.cvs_fig, 260, 300, scale=150,
                                color=ACCENT, dim_color=CARD2)

        self.reader = CSIReader(args.port, args.baud, self.buf,
                                self.stats, self.stop_flag)
        self.reader.start()

        self.root.after(300, self.tick)
        self.root.after(90, self.anim_tick)

    # ---------------- UI ----------------
    def _build_ui(self):
        r = self.root
        r.title("守望 · 实时人体状态看板")
        r.geometry("1280x720")
        r.configure(bg=BG)
        r.minsize(1100, 660)
        # 看板建议置顶，避免被其他窗口挡住
        if getattr(self.args, "topmost", True):
            try:
                r.attributes("-topmost", True)
            except Exception:
                pass

        top = tk.Frame(r, bg=CARD, height=54)
        top.pack(fill="x", side="top")
        top.pack_propagate(False)
        tk.Label(top, text="守望", bg=CARD, fg=ACCENT,
                 font=("微软雅黑", 17, "bold")).pack(side="left", padx=(18, 6))
        tk.Label(top, text="实时人体状态监测", bg=CARD, fg=TEXT,
                 font=("微软雅黑", 11)).pack(side="left")
        tk.Label(top, text="图为人形示意（非姿态重建）", bg=CARD, fg=DIM,
                 font=("微软雅黑", 9)).pack(side="left", padx=16)
        self.lbl_link = tk.Label(top, text="● 连接中…", bg=CARD, fg=ORANGE,
                                 font=("Consolas", 11))
        self.lbl_link.pack(side="right", padx=18)

        body = tk.Frame(r, bg=BG)
        body.pack(fill="both", expand=True, padx=12, pady=12)

        # ---- 左 ----
        left = tk.Frame(body, bg=BG, width=252)
        left.pack(side="left", fill="y", padx=(0, 10))
        left.pack_propagate(False)

        c1 = tk.Frame(left, bg=CARD, height=104)
        c1.pack(fill="x", pady=(0, 8))
        c1.pack_propagate(False)
        tk.Label(c1, text="占用状态", bg=CARD, fg=DIM,
                 font=("微软雅黑", 10)).pack(anchor="w", padx=14, pady=(10, 0))
        self.lbl_present = tk.Label(c1, text="检测中…", bg=CARD, fg=ORANGE,
                                    font=("微软雅黑", 27, "bold"))
        self.lbl_present.pack(anchor="w", padx=14)

        c2 = tk.Frame(left, bg=CARD, height=150)
        c2.pack(fill="x", pady=(0, 8))
        c2.pack_propagate(False)
        tk.Label(c2, text="当前动作", bg=CARD, fg=DIM,
                 font=("微软雅黑", 10)).pack(anchor="w", padx=14, pady=(10, 0))
        self.lbl_action = tk.Label(c2, text="—", bg=CARD, fg=ACCENT,
                                   font=("微软雅黑", 30, "bold"))
        self.lbl_action.pack(anchor="w", padx=14)
        self.lbl_conf = tk.Label(c2, text="", bg=CARD, fg=TEXT,
                                 font=("Consolas", 11))
        self.lbl_conf.pack(anchor="w", padx=14)
        self.cvs_conf = tk.Canvas(c2, height=9, bg=CARD2,
                                  highlightthickness=0)
        self.cvs_conf.pack(fill="x", padx=14, pady=(6, 0))

        c3 = tk.Frame(left, bg=CARD)
        c3.pack(fill="both", expand=True)
        self.lbl_metrics = {}
        for cn, key in [("人数", "people"), ("灵敏度分", "score"),
                        ("实时 std", "std"), ("触发阈值", "thr"),
                        ("电平偏移", "shift"), ("采样率", "fps"),
                        ("RSSI", "rssi")]:
            f = tk.Frame(c3, bg=CARD)
            f.pack(fill="x", padx=14, pady=4)
            tk.Label(f, text=cn, bg=CARD, fg=DIM,
                     font=("微软雅黑", 10)).pack(side="left")
            lb = tk.Label(f, text="—", bg=CARD, fg=TEXT,
                          font=("Consolas", 11, "bold"))
            lb.pack(side="right")
            self.lbl_metrics[key] = lb
        tk.Label(c3, text="※ 单链路只能判「有人/无人」，\n   无法数出几个人（物理限制）",
                 bg=CARD, fg=DIM, justify="left",
                 font=("微软雅黑", 8)).pack(anchor="w", padx=14, pady=(4, 8))

        # ---- 中：人形 ----
        mid = tk.Frame(body, bg=CARD, width=330)
        mid.pack(side="left", fill="y", padx=(0, 10))
        mid.pack_propagate(False)
        tk.Label(mid, text="人体状态示意", bg=CARD, fg=DIM,
                 font=("微软雅黑", 10)).pack(anchor="w", padx=14, pady=(10, 0))
        self.cvs_fig = tk.Canvas(mid, bg=CARD, highlightthickness=0,
                                 width=320, height=560)
        self.cvs_fig.pack(fill="both", expand=True, padx=6, pady=6)
        self.cvs_fig.bind("<Configure>", self._on_fig_resize)

        # ---- 右 ----
        right = tk.Frame(body, bg=BG)
        right.pack(side="left", fill="both", expand=True)

        figf = Figure(figsize=(6.4, 2.6), dpi=100, facecolor=CARD)
        self.ax = figf.add_subplot(111)
        self.ax.set_facecolor(CARD)
        self.ax.tick_params(colors=DIM, labelsize=8)
        for s in self.ax.spines.values():
            s.set_color(CARD2)
        self.ax.set_title("实时信号幅度（人在动时会明显抖）", color=TEXT,
                          fontsize=10, pad=5)
        self.ax.set_xlabel("时间 (秒)", color=DIM, fontsize=8)
        self.ax.grid(alpha=0.15, color=DIM)
        (self.line,) = self.ax.plot([], [], color=ACCENT, linewidth=1.2)

        self.canvas = FigureCanvasTkAgg(figf, master=right)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, pady=(0, 8))

        c4 = tk.Frame(right, bg=CARD, height=230)
        c4.pack(fill="x")
        c4.pack_propagate(False)
        tk.Label(c4, text="各类别概率", bg=CARD, fg=DIM,
                 font=("微软雅黑", 10)).pack(anchor="w", padx=14, pady=(8, 2))
        self.prob_frame = tk.Frame(c4, bg=CARD)
        self.prob_frame.pack(fill="both", expand=True, padx=14, pady=(0, 8))

    def _on_fig_resize(self, e):
        if hasattr(self, "fig1"):
            self.fig1.cx = e.width // 2
            self.fig1.cy = int(e.height * 0.52)
            self.fig1.scale = max(90, min(170, int(e.height * 0.26)))

    # ---------------- 动画 ----------------
    def anim_tick(self):
        now = time.time()
        dt = now - self._last_anim
        self._last_anim = now
        try:
            if hasattr(self, "fig1"):
                self.fig1.update(min(dt, 0.2))
                self.fig1.draw()
        except Exception as e:
            print(f"动画出错: {e}")
        self.root.after(120, self.anim_tick)

    # ---------------- 主循环 ----------------
    def tick(self):
        try:
            self._update()
        except Exception as e:
            print(f"更新出错: {e}")
        self.root.after(400, self.tick)

    def _update(self):
        now = time.time()
        dt = now - self.t0
        self._fps = self.stats["frames"] / dt if dt > 0 else 0
        self._rssi = self.stats["rssi"]

        if self.reader.error:
            self.lbl_link.config(text=f"● 串口错误: {self.reader.error[:26]}",
                                 fg=RED)
        elif len(self.buf) < 10:
            self.lbl_link.config(text="● 等待数据…", fg=ORANGE)
        else:
            self.lbl_link.config(
                text=f"● {self._fps:.0f} Hz   {self._rssi} dBm", fg=GREEN)

        if len(self.buf) >= 20:
            arr = list(self.buf)[-int(self.fs_nominal * 6):]
            ts = np.array([x[0] for x in arr]) - arr[0][0]
            amp = np.array([x[2].mean() for x in arr])
            self.line.set_data(ts, amp)
            self.ax.set_xlim(0, max(6.0, ts[-1]))
            lo, hi = np.percentile(amp, 2), np.percentile(amp, 98)
            pad = max(0.4, (hi - lo) * 0.3)
            self.ax.set_ylim(lo - pad, hi + pad)
            # matplotlib 重绘最耗 CPU，限制到最多每 0.8 秒一次
            if now - getattr(self, "_last_draw", 0) > 0.8:
                self._last_draw = now
                self.canvas.draw_idle()
            recent = amp[-int(self.fs_nominal):]
            self.motion = (float(np.sqrt(np.mean(np.diff(recent) ** 2)))
                           if len(recent) > 2 else 0.0)

        if len(self.buf) >= self.need and now - self.last_pred >= self.pred_interval:
            self.last_pred = now
            arr = list(self.buf)[-self.need:]
            a = np.array([x[2] for x in arr])
            p = np.array([x[3] for x in arr])

            # ---- 相干门：先判断这次测量可不可信 ----
            self.rssi_hist.append(self._rssi)
            try:
                from dsp import coherence_gate
                cal_r = (self.calib["rssi"]["mean"]
                         if self.calib and "rssi" in self.calib else None)
                ok, reason = coherence_gate(self.rssi_hist, self._fps,
                                            self.amp_hist,
                                            calib_rssi=cal_r)
            except Exception:
                ok, reason = True, "ok"
            self.q_ok, self.q_reason = ok, reason

            # 信号质量不足时，宁可输出"无法判断"
            # 注意：只有【硬故障】才阻断判断。漂移/抖动只做警告，
            # 因为人一活动 RSSI 就会变几 dB，那不是环境漂移。
            HARD_FAIL = ("无数据", "采样率不足", "RSSI 异常")
            self.q_warn = (not self.q_ok) and (self.q_reason not in HARD_FAIL)
            if (not self.q_ok) and (self.q_reason in HARD_FAIL):
                self.present = None
                self.people = 0
                self.score = 1.0
                self._render()
                return

            # 正确的时间域指标：每个子载波各自算时间标准差，再平均
            # （对整个矩阵求 std 会被"子载波之间的幅度差"淹没，这是 v1 的 bug）
            std = float(a.std(axis=0).mean())
            dif = float(np.sqrt(np.mean(np.diff(a, axis=0) ** 2)))
            self.std_now, self.dif_now = std, dif

            # ---- 自适应基线：用历史 10% 分位数（最安静水平）----
            self.std_hist.append(std)
            self.dif_hist.append(dif)
            if len(self.std_hist) >= 10:
                self.base_std = float(np.percentile(self.std_hist, 10))
                self.base_dif = float(np.percentile(self.dif_hist, 10))
            else:
                self.base_std = std
                self.base_dif = dif

            # 灵敏度：<1 更敏感
            sens = getattr(self.args, "sens", 0.6)
            r_std = std / max(self.base_std, 0.05)
            r_dif = dif / max(self.base_dif, 0.05)
            if self.calib:
                # 用空房间校准出来的固定阈值（更稳，不受当前活动影响）
                t = self.calib["thresholds"]
                self.thr_std = t["std"] * sens
                self.thr_dif = t["dif"] * sens
                self.thr_shift = t["level_shift"] * sens
            else:
                self.thr_std = self.base_std * 1.25 * sens
                self.thr_dif = self.base_dif * 1.15 * sens
            motion_on = (std > self.thr_std) or (dif > self.thr_dif)

            # ---- 电平漂移判据（人体在场改变平均幅度）----
            ma = float(a.mean())
            self.mean_amp = ma
            self.amp_hist.append(ma)
            if len(self.amp_hist) >= 8:
                self.base_amp = float(np.percentile(self.amp_hist, 10))
                self.level_shift = abs(ma - self.base_amp) / (self.base_amp + 1e-6)
            level_on = self.level_shift > self.thr_shift * sens

            # ---- 综合判定：触发后保持 hold_sec，避免闪烁 ----
            if motion_on or level_on:
                self._hold_until = now + self.hold_sec
            self.present = (now < self._hold_until) or motion_on or level_on
            self.people = 1 if self.present else 0

            # 综合灵敏度分数（给人看的）
            self.score = max(r_std, r_dif, 1.0 + self.level_shift / 0.05)

            if self.clf is not None:
                x = np.array([feats(a, p)], dtype=np.float32)
                pr = self.clf.predict_proba(x)[0]
                self.proba = pr
                k = int(np.argmax(pr))
                self.hist.append(self.labels[k])
                vote = Counter(self.hist).most_common(1)[0][0]
                self.cur_label = vote
                self.cur_conf = float(pr[self.labels.index(vote)])

        # 驱动人形
        if hasattr(self, "fig1"):
            if getattr(self.args, "preview", False):
                # 预览模式：每 2.5 秒轮换一个姿态，用来看效果
                seq = ["stand", "walk", "squat", "sit", "wave", "fall"]
                idx = int((now - self.t0) / 2.5) % len(seq)
                self.fig1.set_pose(seq[idx])
                self.fig1.set_energy(max(0.8, self.motion), True)
            elif self.clf is not None and self.cur_label != "—":
                self.fig1.set_pose(self.CN.get(self.cur_label,
                                               self.cur_label))
                self.fig1.set_energy(self.motion, self.present)
            elif self.present is False:
                self.fig1.set_pose("absent")
                self.fig1.set_energy(0, False)
            else:
                self.fig1.set_pose("stand")
                self.fig1.set_energy(self.motion, self.present)

        self._render()

    def _render(self):
        if not self.q_ok and self.q_reason in ("无数据", "采样率不足", "RSSI 异常"):
            # 硬故障：信号根本不可用，不输出判断
            self.lbl_present.config(text="无法判断", fg=ORANGE)
            self.lbl_action.config(text=self.q_reason, fg=ORANGE)
        elif getattr(self, "q_warn", False):
            # 软告警：仍然判断，但标注提示
            if self.present:
                self.lbl_present.config(text="有人", fg=GREEN)
            else:
                self.lbl_present.config(text="无人", fg=DIM)
            self.lbl_action.config(text=f"⚠ {self.q_reason}", fg=ORANGE)
        elif self.present is None:
            self.lbl_present.config(text="检测中…", fg=ORANGE)
        elif self.present:
            self.lbl_present.config(text="有人", fg=GREEN)
        else:
            self.lbl_present.config(text="无人", fg=DIM)

        if self.clf is not None and self.cur_label != "—":
            self.lbl_action.config(text=self.CN.get(self.cur_label,
                                                    self.cur_label))
            self.lbl_conf.config(text=f"置信度 {self.cur_conf*100:.0f}%")
            w = max(1, self.cvs_conf.winfo_width())
            self.cvs_conf.delete("all")
            self.cvs_conf.create_rectangle(
                0, 0, int(w * self.cur_conf), 9, fill=ACCENT, outline="")
        elif self.clf is None:
            self.lbl_action.config(text="未加载模型", fg=DIM)
            self.lbl_conf.config(text="人形随活动强度摆动")

        self.lbl_metrics["people"].config(
            text=("—" if (not self.q_ok and
                          self.q_reason not in ("无数据", "ok")) else
                  ("0 人" if self.present is False else
                   ("≥1 人" if self.present else "—"))))
        self.lbl_metrics["motion"].config(text=f"{self.motion:.2f}") if "motion" in self.lbl_metrics else None
        self.lbl_metrics["score"].config(
            text=f"{self.score:.2f}×",
            fg=GREEN if self.score > 1.25 else TEXT)
        self.lbl_metrics["std"].config(text=f"{self.std_now:.2f}")
        self.lbl_metrics["thr"].config(text=f"{self.thr_std:.2f}")
        self.lbl_metrics["shift"].config(
            text=f"{self.level_shift*100:.1f}%",
            fg=ORANGE if self.level_shift > self.thr_shift else TEXT)
        self.lbl_metrics["fps"].config(text=f"{self._fps:.0f} Hz")
        self.lbl_metrics["rssi"].config(text=f"{self._rssi} dBm")

        if self.proba is not None:
            for w in self.prob_frame.winfo_children():
                w.destroy()
            order = np.argsort(self.proba)[::-1]
            for i in order:
                lab = self.labels[i]
                pv = float(self.proba[i])
                row = tk.Frame(self.prob_frame, bg=CARD)
                row.pack(fill="x", pady=1)
                tk.Label(row, text=self.CN.get(lab, lab), bg=CARD, fg=TEXT,
                         width=8, anchor="w",
                         font=("微软雅黑", 9)).pack(side="left")
                cv = tk.Canvas(row, height=13, bg=CARD2,
                               highlightthickness=0)
                cv.pack(side="left", fill="x", expand=True, padx=6)
                cv.update_idletasks()
                w = max(60, cv.winfo_width())
                cv.create_rectangle(0, 0, int(w * pv), 13,
                                    fill=GREEN if pv > 0.5 else BLUE,
                                    outline="")
                tk.Label(row, text=f"{pv*100:>3.0f}%", bg=CARD, fg=DIM,
                         width=5, anchor="e",
                         font=("Consolas", 9)).pack(side="right")
        elif self.clf is None:
            if not self.prob_frame.winfo_children():
                tk.Label(self.prob_frame,
                         text="加载模型后显示：\n"
                              "python dashboard.py --model raw/demo_model.pkl",
                         bg=CARD, fg=DIM, justify="left",
                         font=("微软雅黑", 9)).pack(anchor="w")

    def stop(self):
        self.stop_flag.set()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="raw/demo_model.pkl")
    ap.add_argument("--port", default="COM12")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--preview", action="store_true",
                    help="姿态预览：轮换展示 7 种人形姿态（不依赖模型，用于看效果）")
    ap.add_argument("--topmost", dest="topmost", action="store_true",
                    default=True, help="窗口置顶（默认开启）")
    ap.add_argument("--no-topmost", dest="topmost", action="store_false",
                    help="不置顶")
    ap.add_argument("--sens", type=float, default=0.6,
                    help="灵敏度倍数：<1 更敏感（更易报有人），>1 更保守。"
                         "默认 0.6（很敏感），建议范围 0.4 ~ 1.5")
    args = ap.parse_args()

    root = tk.Tk()
    app = Dashboard(root, args)

    def on_close():
        app.stop()
        time.sleep(0.2)
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)
    root.mainloop()


if __name__ == "__main__":
    main()
