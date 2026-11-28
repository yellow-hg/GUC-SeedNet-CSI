# -*- coding: utf-8 -*-
r"""
守望 · 数据采集助手（GUI）

特点:
    · 点按钮就能采，不用记命令
    · 左侧 9 类动作清单，实时显示进度
    · 中间大字显示"现在做什么动作"+倒计时
    · 右侧信号质量实时指示（采样率/RSSI/std），不合格标红
    · 自动按 5秒准备 → 响铃 → 录10秒 → 保存 → 1.5秒间隔 循环
    · 采完自动统计，不合格的段可以单独重录

用法:
    python collect_gui.py
    python collect_gui.py --port COM12 --session p1

输出:
    raw/<session>_<label>_<序号>.csv   （和 collect.py 完全一致）
"""
import argparse
import csv
import os
import sys
import threading
import time
from collections import deque

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import tkinter as tk
from tkinter import messagebox

import serial
from csi_io import parse_csi_line

# ---------------- 配置 ----------------
BG = "#0F1419"
CARD = "#1A2332"
CARD2 = "#232F42"
GREEN = "#2ECC71"
ORANGE = "#E67E22"
RED = "#E74C3C"
TEXT = "#ECF0F1"
DIM = "#7F8C8D"
ACCENT = "#3498DB"
TEAL = "#1ABC9C"
PURPLE = "#9B59B6"

N_SUB = 64
IQ_LEN = N_SUB * 2

CLASSES = [
    ("empty",   "无人",     30, "所有人离开房间并关门"),
    ("walk",    "行走",     30, "沿垂直连线方向来回走"),
    ("run",     "跑步",     30, "原地跑，2~3 步/秒"),
    ("turn",    "转身",     30, "原地左右转 180°"),
    ("jump",    "跳跃",     30, "原地向上跳，落地轻"),
    ("wave",    "挥手",     30, "站立不动，双臂大幅挥"),
    ("squat",   "蹲下",     30, "蹲到底再起立"),
    ("fastsit", "快速坐下", 30, "快坐进椅子，绝不倒地"),
    ("fall",    "跌倒",     60, "倒地后静止2秒，必须软垫"),
]

COUNTDOWN_SEC = 5.0
RECORD_SEC = 10.0
GAP_SEC = 1.5


def beep_high():
    try:
        import winsound
        for _ in range(3):
            winsound.Beep(1200, 120)
            time.sleep(0.06)
    except Exception:
        pass


def beep_low():
    try:
        import winsound
        winsound.Beep(500, 300)
    except Exception:
        pass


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
            self.stats["lines"] += 1
            p = parse_csi_line(line)
            if p is None:
                continue
            rssi, iq = p
            if iq.size < 4:
                continue
            self.buf.append((time.time(), rssi, iq))
            self.stats["frames"] += 1
            self.stats["rssi"] = rssi
        try:
            ser.close()
        except Exception:
            pass


class CollectGUI:
    def __init__(self, root, args):
        self.root = root
        self.args = args
        self.session = args.session
        self.outdir = args.outdir
        self.countdown = float(getattr(args, "pre_delay", 0) or COUNTDOWN_SEC)

        self.buf = deque(maxlen=4000)
        self.stats = {"lines": 0, "frames": 0, "rssi": 0}
        self.stop_flag = threading.Event()

        self.state = "idle"      # idle / countdown / recording / gap / done
        self.cur_class = 0
        self.seg_idx = 1
        self.t_state = 0.0
        self.rec_rows = []
        self.rec_t0 = 0.0
        self.done_count = {}
        self.bad_segs = {}
        self.quality = {"fps": 0.0, "rssi": 0, "std": 0.0}
        self.q_ok = False
        self.frame_at_start = 0

        os.makedirs(self.outdir, exist_ok=True)

        # 载入空房间基准（用于判断"房间里到底有没有人"）
        self.baseline = None
        bp = os.path.join(self.outdir, "baseline_empty.json")
        if os.path.exists(bp):
            try:
                import json
                with open(bp, encoding="utf-8") as f:
                    self.baseline = json.load(f)
            except Exception:
                self.baseline = None
        self.live_std = 0.0
        self.live_shift = 0.0
        self.amp_ref = None
        self._build_ui()

        self.reader = Reader(args.port, args.baud, self.buf,
                             self.stats, self.stop_flag)
        self.reader.start()

        self.root.after(100, self.tick)

    # ---------------- UI ----------------
    def _build_ui(self):
        r = self.root
        r.title("守望 · 数据采集助手")
        r.geometry("1200x760")
        r.configure(bg=BG)
        r.minsize(1080, 700)

        top = tk.Frame(r, bg=CARD, height=52)
        top.pack(fill="x")
        top.pack_propagate(False)
        tk.Label(top, text="守望 · 数据采集助手", bg=CARD, fg=ACCENT,
                 font=("微软雅黑", 16, "bold")).pack(side="left", padx=18)
        self.lbl_link = tk.Label(top, text="● 连接中…", bg=CARD, fg=ORANGE,
                                 font=("Consolas", 11))
        self.lbl_link.pack(side="right", padx=18)
        tk.Label(top, text=f"场次 {self.session}", bg=CARD, fg=DIM,
                 font=("微软雅黑", 10)).pack(side="right", padx=10)

        body = tk.Frame(r, bg=BG)
        body.pack(fill="both", expand=True, padx=12, pady=10)

        # ---- 左：类别清单 ----
        left = tk.Frame(body, bg=CARD, width=310)
        left.pack(side="left", fill="y", padx=(0, 10))
        left.pack_propagate(False)
        tk.Label(left, text="动作清单（点一行选中）", bg=CARD, fg=DIM,
                 font=("微软雅黑", 10)).pack(anchor="w", padx=12, pady=(10, 6))

        self.cls_frames = []
        for i, (tag, cn, total, tip) in enumerate(CLASSES):
            f = tk.Frame(left, bg=CARD2, height=54)
            f.pack(fill="x", padx=10, pady=2)
            f.pack_propagate(False)
            f.bind("<Button-1>", lambda e, idx=i: self.select_class(idx))

            name = tk.Label(f, text=f"{cn}", bg=CARD2, fg=TEXT,
                            font=("微软雅黑", 12, "bold"))
            name.pack(anchor="w", padx=10, pady=(5, 0))
            name.bind("<Button-1>", lambda e, idx=i: self.select_class(idx))

            prog = tk.Label(f, text=f"0 / {total}", bg=CARD2, fg=DIM,
                            font=("Consolas", 10))
            prog.pack(anchor="w", padx=10)
            prog.bind("<Button-1>", lambda e, idx=i: self.select_class(idx))

            self.cls_frames.append({"frame": f, "name": name, "prog": prog,
                                    "total": total, "tag": tag, "cn": cn})

        # ---- 中：主操作区 ----
        mid = tk.Frame(body, bg=BG)
        mid.pack(side="left", fill="both", expand=True, padx=(0, 10))

        c_main = tk.Frame(mid, bg=CARD)
        c_main.pack(fill="both", expand=True, pady=(0, 10))

        self.lbl_stage = tk.Label(c_main, text="待开始", bg=CARD, fg=DIM,
                                  font=("微软雅黑", 12))
        self.lbl_stage.pack(pady=(18, 0))

        self.lbl_action = tk.Label(c_main, text="选择一个动作", bg=CARD,
                                   fg=ACCENT, font=("微软雅黑", 34, "bold"))
        self.lbl_action.pack(pady=4)

        self.lbl_tip = tk.Label(c_main, text="", bg=CARD, fg=DIM,
                                font=("微软雅黑", 11))
        self.lbl_tip.pack()

        self.lbl_count = tk.Label(c_main, text="—", bg=CARD, fg=ORANGE,
                                  font=("Consolas", 56, "bold"))
        self.lbl_count.pack(pady=6)

        self.cvs_bar = tk.Canvas(c_main, height=14, bg=CARD2,
                                 highlightthickness=0)
        self.cvs_bar.pack(fill="x", padx=40, pady=(0, 16))

        # 按钮区
        btns = tk.Frame(mid, bg=BG)
        btns.pack(fill="x")
        self.btn_start = tk.Button(btns, text="▶  开始采集", command=self.start,
                                   bg=GREEN, fg="#0F1419",
                                   font=("微软雅黑", 13, "bold"),
                                   relief="flat", padx=24, pady=10)
        self.btn_start.pack(side="left", padx=4)
        self.btn_stop = tk.Button(btns, text="■  停止", command=self.stop,
                                  bg=CARD2, fg=TEXT,
                                  font=("微软雅黑", 12),
                                  relief="flat", padx=18, pady=10,
                                  state="disabled")
        self.btn_stop.pack(side="left", padx=4)
        tk.Button(btns, text="↻  重录本段", command=self.redo,
                  bg=ORANGE, fg="#0F1419", font=("微软雅黑", 12),
                  relief="flat", padx=16, pady=10).pack(side="left", padx=4)
        tk.Button(btns, text="⏭  跳过本类", command=self.skip_class,
                  bg=CARD2, fg=TEXT, font=("微软雅黑", 12),
                  relief="flat", padx=16, pady=10).pack(side="left", padx=4)

        # ---- 右：信号质量 ----
        right = tk.Frame(body, bg=CARD, width=290)
        right.pack(side="left", fill="y")
        right.pack_propagate(False)

        tk.Label(right, text="信号质量（绿=可采，红=不合格）", bg=CARD, fg=DIM,
                 font=("微软雅黑", 10)).pack(anchor="w", padx=12, pady=(10, 6))

        self.q_labels = {}
        for key, name, unit in [("fps", "采样率", "Hz"),
                                ("rssi", "RSSI", "dBm"),
                                ("std", "幅度波动", "")]:
            f = tk.Frame(right, bg=CARD)
            f.pack(fill="x", padx=12, pady=5)
            tk.Label(f, text=name, bg=CARD, fg=DIM,
                     font=("微软雅黑", 10)).pack(side="left")
            lb = tk.Label(f, text="—", bg=CARD, fg=TEXT,
                          font=("Consolas", 13, "bold"))
            lb.pack(side="right")
            self.q_labels[key] = lb

        self.lbl_verdict = tk.Label(right, text="等待数据…", bg=CARD2,
                                    fg=DIM, font=("微软雅黑", 12, "bold"),
                                    pady=10)
        self.lbl_verdict.pack(fill="x", padx=12, pady=(14, 10))

        tk.Label(right, text="本次统计", bg=CARD, fg=DIM,
                 font=("微软雅黑", 10)).pack(anchor="w", padx=12, pady=(6, 2))
        self.lbl_summary = tk.Label(right, text="已采 0 条", bg=CARD, fg=TEXT,
                                    justify="left", anchor="nw",
                                    font=("Consolas", 10))
        self.lbl_summary.pack(fill="both", expand=True, padx=12, pady=(0, 10))

        self.select_class(0)

    # ---------------- 交互 ----------------
    def select_class(self, idx):
        if self.state not in ("idle", "done"):
            return
        self.cur_class = idx
        self.seg_idx = 1
        for i, c in enumerate(self.cls_frames):
            bg = ACCENT if i == idx else CARD2
            c["frame"].config(bg=bg)
            c["name"].config(bg=bg)
            c["prog"].config(bg=bg)
        tag, cn, total, tip = CLASSES[idx]
        self.lbl_action.config(text=cn)
        self.lbl_tip.config(text=tip)
        self.lbl_stage.config(text=f"第 {self.seg_idx} / {total} 段")
        self.lbl_count.config(text="—")

    def start(self):
        if self.state not in ("idle", "done"):
            return
        self.state = "countdown"
        self.t_state = time.time()
        self.btn_start.config(state="disabled")
        self.btn_stop.config(state="normal")

    def stop(self):
        self.state = "idle"
        self.btn_start.config(state="normal")
        self.btn_stop.config(state="disabled")
        self.lbl_stage.config(text="已停止")
        self.lbl_count.config(text="—")

    def redo(self):
        """重录：删除上一段文件，回退序号"""
        if self.state != "idle" or self.seg_idx <= 1:
            return
        if not messagebox.askyesno("重录", "删除上一段并重新录制？"):
            return
        self.seg_idx -= 1
        tag = CLASSES[self.cur_class][0]
        path = os.path.join(
            self.outdir, f"{self.session}_{tag}_{self.seg_idx:03d}.csv")
        if os.path.exists(path):
            try:
                os.remove(path)
            except Exception:
                pass
        self.done_count[tag] = max(0, self.done_count.get(tag, 1) - 1)
        self._refresh_progress()
        self.lbl_stage.config(text=f"第 {self.seg_idx} 段（重录）")

    def skip_class(self):
        if self.state not in ("idle", "done"):
            return
        self.cur_class = min(self.cur_class + 1, len(CLASSES) - 1)
        self.select_class(self.cur_class)

    def _refresh_progress(self):
        tot_done = 0
        for i, c in enumerate(self.cls_frames):
            d = self.done_count.get(c["tag"], 0)
            tot_done += d
            c["prog"].config(text=f"{d} / {c['total']}")
        lines = [f"已采 {tot_done} 条"]
        for tag, cn, total, _ in CLASSES:
            d = self.done_count.get(tag, 0)
            if d:
                lines.append(f"  {cn:<6} {d}/{total}")
        self.lbl_summary.config(text="\n".join(lines))

    # ---------------- 主循环 ----------------
    def tick(self):
        try:
            self._update()
        except Exception as e:
            print(f"tick error: {e}")
        self.root.after(80, self.tick)

    def _update(self):
        now = time.time()
        fps_now = 0.0

        # 实时质量
        if len(self.buf) >= 100:
            arr = list(self.buf)[-200:]
            dur = arr[-1][0] - arr[0][0]
            fps_now = (len(arr) - 1) / dur if dur > 0 else 0
            A = np.array([x[2].astype(np.float32).reshape(-1, 2) for x in arr])
            amp = np.sqrt(A[:, :, 0] ** 2 + A[:, :, 1] ** 2)
            std = float(amp.std(axis=0).mean())
            rssi = int(np.mean([x[1] for x in arr]))
            self.quality = {"fps": fps_now, "rssi": rssi, "std": std}
            # 维护最近 RSSI 序列（用于跨度判据）
            if not hasattr(self, "rssi_hist"):
                self.rssi_hist = []
            self.rssi_hist.append(rssi)
            if len(self.rssi_hist) > 60:
                self.rssi_hist = self.rssi_hist[-60:]

            self.q_labels["fps"].config(
                text=f"{fps_now:.0f} Hz",
                fg=GREEN if fps_now >= 180 else (ORANGE if fps_now >= 120
                                                 else RED))
            self.q_labels["rssi"].config(
                text=f"{rssi} dBm",
                fg=GREEN if -55 <= rssi <= -40 else
                (ORANGE if -65 <= rssi <= -35 else RED))
            self.q_labels["std"].config(text=f"{std:.2f}")

            ok = (fps_now >= 150) and (-68 <= rssi <= -35)
            self.q_ok = ok

            # ---- 判断"房间里有没有人"（相对空房间基准）----
            self.live_std = std
            ma = float(amp.mean())
            if self.amp_ref is None:
                self.amp_ref = ma
            else:
                self.amp_ref += (ma - self.amp_ref) * 0.02
            self.live_shift = abs(ma - self.amp_ref) / (self.amp_ref + 1e-6)

            occupied = False
            # 判据 1：RSSI 跨度（实测空房间 4dB，有人 30dB，最有效）
            if len(self.rssi_hist) >= 30:
                r_span = max(self.rssi_hist) - min(self.rssi_hist)
                if r_span > 6:
                    occupied = True
            if self.baseline:
                thr_s = self.baseline["thresholds"]["std"]
                thr_l = self.baseline["thresholds"]["level_shift"]
                if (std > thr_s) or (self.live_shift > thr_l):
                    occupied = True

            is_empty_cls = (CLASSES[self.cur_class][0] == "empty")

            if ok and is_empty_cls and occupied:
                self.lbl_verdict.config(
                    text="✗ 检测到有人在活动\n请全部离开房间再开始",
                    bg="#3A1B1B", fg=RED)
            elif ok and is_empty_cls:
                self.lbl_verdict.config(
                    text="⚠ 波动低（可能无人）\n"
                         "但【静止的人检测不到】！\n"
                         "请口头确认：房间真的空了？",
                    bg="#3A2F1B", fg=ORANGE)
            elif ok:
                self.lbl_verdict.config(
                    text="✓ 链路正常，可以采集",
                    bg="#1B3A2A", fg=GREEN)
            else:
                reason = []
                if fps_now < 150:
                    reason.append("采样率低")
                if not (-68 <= rssi <= -35):
                    reason.append("RSSI 异常")
                self.lbl_verdict.config(text="✗ 链路异常：" + "、".join(reason),
                                        bg="#3A1B1B", fg=RED)

        # 链路
        if self.reader.error:
            self.lbl_link.config(text=f"● 串口错误", fg=RED)
        elif len(self.buf) < 50:
            self.lbl_link.config(text="● 等待数据…", fg=ORANGE)
        else:
            self.lbl_link.config(text=f"● {fps_now:.0f} Hz", fg=GREEN)

        tag, cn, total, tip = CLASSES[self.cur_class]

        # ---- 状态机 ----
        if self.state == "countdown":
            # 出门延时只用于第 1 段，之后用普通倒计时
            cd = self.countdown if self.seg_idx == 1 else COUNTDOWN_SEC
            left = cd - (now - self.t_state)
            if left <= 0:
                self._begin_record()
            else:
                self.lbl_stage.config(text=f"第 {self.seg_idx} / {total} 段")
                self.lbl_count.config(text=f"{left:.0f}")
                self._set_bar(1 - left / cd, ORANGE)

        elif self.state == "recording":
            el = now - self.t_state
            self.lbl_count.config(text=f"{RECORD_SEC - el:.1f}s")
            self._set_bar(min(1.0, el / RECORD_SEC), RED)
            if el >= RECORD_SEC:
                self._finish_record()

        elif self.state == "gap":
            el = now - self.t_state
            self.lbl_count.config(text="")
            if el >= GAP_SEC:
                if self.seg_idx > total:
                    self.state = "done"
                    self._refresh_progress()
                    self.lbl_stage.config(text="本类完成")
                    self.lbl_count.config(text="✓")
                    self._set_bar(1.0, GREEN)
                    self.btn_start.config(state="normal")
                    self.btn_stop.config(state="disabled")
                else:
                    self.state = "countdown"
                    self.t_state = now

    def _set_bar(self, frac, color):
        w = max(10, self.cvs_bar.winfo_width())
        self.cvs_bar.delete("all")
        self.cvs_bar.create_rectangle(0, 0, int(w * frac), 14,
                                      fill=color, outline="")

    def _begin_record(self):
        self.state = "recording"
        self.t_state = time.time()
        self.rec_rows = []
        self._last_ts = 0.0
        self.frame_at_start = self.stats["frames"]
        self.lbl_stage.config(text=f"● 录制中 · 第 {self.seg_idx} 段")
        beep_high()

    def _finish_record(self):
        beep_low()
        tag, cn, total, tip = CLASSES[self.cur_class]
        path = os.path.join(
            self.outdir, f"{self.session}_{tag}_{self.seg_idx:03d}.csv")
        try:
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                for r in self.rec_rows:
                    w.writerow(r)
            n = len(self.rec_rows)
            self.done_count[tag] = self.done_count.get(tag, 0) + 1
            self.lbl_stage.config(text=f"✓ 已保存 {n} 帧 → {os.path.basename(path)}")
            self._refresh_progress()
        except Exception as e:
            self.lbl_stage.config(text=f"保存失败: {e}")
        self.seg_idx += 1
        self.state = "gap"
        self.t_state = time.time()

    def _collect_rows(self):
        """把缓冲里【新到】的帧追加进 rec_rows（每次 pump 都会调用）"""
        last = getattr(self, "_last_ts", 0.0)
        for ts, rssi, iq in list(self.buf):
            if ts < self.t_state or ts <= last:
                continue
            v = np.zeros(IQ_LEN, dtype=np.int32)
            n = min(iq.size, IQ_LEN)
            v[:n] = iq[:n]
            self.rec_rows.append(
                [len(self.rec_rows), f"{ts - self.t_state:.3f}", rssi, N_SUB]
                + v.tolist())
            last = ts
        self._last_ts = last

    def stop_all(self):
        self.stop_flag.set()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM12")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--session", default="p1")
    ap.add_argument("--outdir", default="raw")
    ap.add_argument("--pre-delay", type=float, default=0,
                    help="每段开始前的等待秒数（采空房间时设 60，给人出门）")
    args = ap.parse_args()

    root = tk.Tk()
    app = CollectGUI(root, args)

    # 每次刷新时把缓冲里的帧搬进 rec_rows
    def pump():
        if app.state == "recording":
            app._collect_rows()
        root.after(60, pump)
    root.after(60, pump)

    def on_close():
        app.stop_all()
        time.sleep(0.2)
        root.destroy()
    root.protocol("WM_DELETE_WINDOW", on_close)
    root.mainloop()


if __name__ == "__main__":
    main()
