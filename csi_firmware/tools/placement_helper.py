# -*- coding: utf-8 -*-
r"""
板子摆放助手 —— 实时显示幅度，帮你找到最佳摆放位置

用法：
    python placement_helper.py --port COM12

操作：
    1. 启动后先保持"空房间"（所有人离开）→ 程序自动记录空房间基线
    2. 然后一个人走到两板之间
    3. 看屏幕上的「人体响应」：降幅 > 20% 说明摆放正确

界面显示：
    · 实时幅度条形图
    · 空房间基线（自动学习）
    · 人体响应百分比
    · 摆放评分
"""
import sys
import time
import threading
import argparse
from collections import deque

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import tkinter as tk
import serial

from csi_io import parse_csi_line
from unified_dataset import N_SUB

BG = "#0F1419"
CARD = "#1A2332"
GREEN = "#2ECC71"
ORANGE = "#E67E22"
RED = "#E74C3C"
TEXT = "#ECF0F1"
DIM = "#7F8C8D"
ACCENT = "#3498DB"


class Reader(threading.Thread):
    def __init__(self, port, baud, buf, stats, stop):
        super().__init__(daemon=True)
        self.port, self.baud = port, baud
        self.buf, self.stats, self.stop = buf, stats, stop

    def run(self):
        try:
            ser = serial.Serial(self.port, self.baud, timeout=0.2)
            ser.setRTS(False)
            ser.setDTR(False)
        except Exception as e:
            self.stats["err"] = str(e)
            return
        while not self.stop.is_set():
            try:
                line = ser.readline().decode("utf-8", errors="ignore").strip()
            except Exception:
                break
            if not line:
                continue
            p = parse_csi_line(line)
            if p is None:
                continue
            r, iq = p
            if iq.size < N_SUB * 2:
                continue
            a = iq.astype(np.float32).reshape(-1, 2)
            amp = np.sqrt(a[:, 0] ** 2 + a[:, 1] ** 2)
            self.buf.append((time.time(), amp.mean(), r))
            self.stats["n"] += 1
        try:
            ser.close()
        except Exception:
            pass


class App:
    WIN = 2.0          # 平均窗口（秒）

    def __init__(self, root, args):
        self.root = root
        self.args = args
        self.buf = deque(maxlen=4000)
        self.stats = {"n": 0, "err": None}
        self.stop = threading.Event()
        self.baseline = None
        self.baseline_samples = deque(maxlen=300)   # 空房间样本
        self.calibrating = True
        self.calib_end = time.time() + args.calib_sec

        self._build()
        Reader(args.port, args.baud, self.buf, self.stats, self.stop).start()
        self.root.after(120, self.tick)

    def _build(self):
        r = self.root
        r.title("守望 · 板子摆放助手")
        r.geometry("900x600")
        r.configure(bg=BG)

        top = tk.Frame(r, bg=CARD, height=60)
        top.pack(fill="x")
        top.pack_propagate(False)
        tk.Label(top, text="板子摆放助手", bg=CARD, fg=ACCENT,
                 font=("微软雅黑", 16, "bold")).pack(side="left", padx=18)
        self.lbl_link = tk.Label(top, text="● 连接中…", bg=CARD, fg=ORANGE,
                                 font=("Consolas", 11))
        self.lbl_link.pack(side="right", padx=18)

        self.lbl_stage = tk.Label(r, bg=BG, fg=ORANGE,
                                  font=("微软雅黑", 22, "bold"))
        self.lbl_stage.pack(pady=(24, 6))

        self.lbl_tip = tk.Label(r, bg=BG, fg=DIM, justify="center",
                                font=("微软雅黑", 12))
        self.lbl_tip.pack(pady=(0, 18))

        # 幅度条
        self.cvs = tk.Canvas(r, height=90, bg=CARD, highlightthickness=0)
        self.cvs.pack(fill="x", padx=40, pady=8)

        self.lbl_amp = tk.Label(r, bg=BG, fg=TEXT,
                                font=("Consolas", 34, "bold"))
        self.lbl_amp.pack(pady=(6, 0))
        self.lbl_base = tk.Label(r, bg=BG, fg=DIM,
                                 font=("Consolas", 14))
        self.lbl_base.pack()

        self.lbl_resp = tk.Label(r, bg=BG, fg=TEXT,
                                 font=("微软雅黑", 30, "bold"))
        self.lbl_resp.pack(pady=(18, 4))

        self.lbl_verdict = tk.Label(r, bg=BG, fg=TEXT,
                                    font=("微软雅黑", 16, "bold"))
        self.lbl_verdict.pack()

        self.lbl_stat = tk.Label(r, bg=BG, fg=DIM,
                                 font=("Consolas", 11))
        self.lbl_stat.pack(side="bottom", pady=12)

    def tick(self):
        try:
            self._update()
        except Exception as e:
            print("tick err:", e)
        self.root.after(150, self.tick)

    def _cur_amp(self):
        """最近 WIN 秒的平均幅度"""
        if not self.buf:
            return None
        t_end = self.buf[-1][0]
        vals = [v for t, v, _ in self.buf if t >= t_end - self.WIN]
        return float(np.mean(vals)) if vals else None

    def _update(self):
        now = time.time()
        n = self.stats["n"]
        if self.stats["err"]:
            self.lbl_link.config(text="● 串口失败", fg=RED)
            return
        self.lbl_link.config(text="● 已连接", fg=GREEN)

        fps = 0
        if len(self.buf) > 30:
            ts = [t for t, _, _ in list(self.buf)[-100:]]
            if ts[-1] > ts[0]:
                fps = (len(ts) - 1) / (ts[-1] - ts[0])
        self.lbl_stat.config(
            text=f"帧数 {n}   采样率 {fps:.0f} Hz   "
                 f"缓冲 {len(self.buf)}")

        cur = self._cur_amp()

        # ---- 校准阶段 ----
        if self.calibrating:
            left = self.calib_end - now
            if left > 0:
                self.lbl_stage.config(
                    text=f"第 1 步：记录空房间基线（{left:.0f} 秒）",
                    fg=ORANGE)
                self.lbl_tip.config(
                    text="请所有人离开房间、关门、不要碰板子")
                if cur is not None:
                    self.baseline_samples.append(cur)
                    self.lbl_amp.config(text=f"{cur:.2f}")
                return
            else:
                if len(self.baseline_samples) < 5:
                    self.calib_end = now + 5
                    return
                self.baseline = float(np.median(self.baseline_samples))
                self.calibrating = False
                self.lbl_stage.config(
                    text="第 2 步：一个人走到两板之间", fg=GREEN)
                self.lbl_tip.config(
                    text="站在两板连线上（距连线 < 25cm），看下方响应值")

        # ---- 测量阶段 ----
        if cur is None:
            return
        resp = (cur / self.baseline - 1) * 100     # 负值=幅度下降

        self.lbl_amp.config(text=f"{cur:.2f}")
        self.lbl_base.config(text=f"空房间基线 {self.baseline:.2f}")
        self.lbl_resp.config(text=f"人体响应 {resp:+.1f}%")

        # 条形图
        w = max(200, self.cvs.winfo_width())
        self.cvs.delete("all")
        self.cvs.create_rectangle(40, 20, w - 40, 70,
                                  outline=DIM, width=1)
        # 基线位置
        bx = 40 + (w - 80) * 0.5
        self.cvs.create_line(bx, 12, bx, 78, fill=DIM, dash=(3, 3))
        self.cvs.create_text(bx, 84, text="基线", fill=DIM,
                             font=("微软雅黑", 9))
        # 当前值（以基线的 50%~120% 为范围）
        frac = (cur / self.baseline - 0.5) / 0.7
        frac = max(0.0, min(1.0, frac))
        cx = 40 + (w - 80) * frac
        col = GREEN if resp < -20 else (ORANGE if resp < -8 else RED)
        self.cvs.create_rectangle(40, 20, cx, 70, fill=col, outline="")

        # 判定
        if resp <= -20:
            self.lbl_resp.config(fg=GREEN)
            self.lbl_verdict.config(
                text="✅ 摆放正确 —— 人体响应强，可以开始采集",
                fg=GREEN)
        elif resp <= -10:
            self.lbl_resp.config(fg=ORANGE)
            self.lbl_verdict.config(
                text="⚠ 响应偏弱 —— 试着让人更靠近两板连线", fg=ORANGE)
        elif resp <= -3:
            self.lbl_resp.config(fg=ORANGE)
            self.lbl_verdict.config(
                text="⚠ 响应很弱 —— 人可能不在菲涅尔区内", fg=ORANGE)
        else:
            self.lbl_resp.config(fg=RED)
            self.lbl_verdict.config(
                text="❌ 几乎没有响应 —— 人不在两板之间，或板子间有遮挡",
                fg=RED)

    def close(self):
        self.stop.set()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM12")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--calib-sec", type=float, default=15)
    args = ap.parse_args()

    root = tk.Tk()
    app = App(root, args)

    def on_close():
        app.close()
        time.sleep(0.2)
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)
    root.mainloop()


if __name__ == "__main__":
    main()
