# -*- coding: utf-8 -*-
r"""
守望 · 采集指挥台

流程：
    屏幕提示 → 倒计时 → 你做动作 → 自动采集 + 自动标注 → 下一个动作

采集内容：
    raw/instruct/<动作>_<序号>.npz   CSI 窗口
    raw/instruct/<动作>_<序号>.jpg   摄像头画面（真值留证）

用法:
    python instruct_gui.py --port COM12 --reps 5 --seconds 8
"""
import sys
import os
import time
import json
import threading
import argparse
from collections import Counter

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import tkinter as tk
import serial
import cv2

from csi_io import parse_csi_line
from unified_dataset import csibench_norm, N_SUB, WIN

# ---------------- 配色 ----------------
BG = "#0B0F14"
CARD = "#151C26"
GREEN = "#2ECC71"
ORANGE = "#F39C12"
RED = "#E74C3C"
TEXT = "#ECF0F1"
DIM = "#7F8C8D"
ACCENT = "#3498DB"
REC = "#E74C3C"

OUT = r"F:\newwork\csi_firmware\tools\raw\instruct"

# 动作序列：(key, 显示名, 屏幕指令)
ACTIONS = [
    ("sit", "坐着", "坐在椅子上，不要动"),
    ("stand", "站立", "站起来，站直不要动"),
    ("walk", "行走", "在两块板子之间来回走"),
    ("wave", "挥手", "站好，双手大幅上下挥动"),
    ("squat", "蹲下", "反复下蹲、起立"),
    ("jump", "跳跃", "原地向上跳"),
    ("turn", "转身", "原地转身（左转右转各一次）"),
    ("empty", "无人", "离开房间，关门，保持静止"),
]


class App:
    def __init__(self, root, args):
        self.root = root
        self.args = args
        self.buf = []
        self.lock = threading.Lock()
        self.recording = False
        self.ser = None
        self.frame = None
        self.stage = "idle"      # idle / countdown / record / done
        self.count = 0
        self.saved = Counter()
        self.current = None
        self._cam_img = None

        os.makedirs(OUT, exist_ok=True)
        self._build()
        self._open_serial()
        self._start_cam()
        self._start_csi()
        self.root.after(100, self.tick)

    # ---------------- UI ----------------
    def _build(self):
        r = self.root
        r.title("守望 · 采集指挥台")
        r.geometry("980x760")
        r.configure(bg=BG)
        r.attributes("-topmost", True)

        # 顶部
        top = tk.Frame(r, bg=CARD, height=52)
        top.pack(fill="x")
        top.pack_propagate(False)
        tk.Label(top, text="守望 · 采集指挥台", bg=CARD, fg=ACCENT,
                 font=("微软雅黑", 15, "bold")).pack(side="left", padx=16)
        self.lbl_link = tk.Label(top, text="● 连接中", bg=CARD, fg=ORANGE,
                                 font=("Consolas", 10))
        self.lbl_link.pack(side="right", padx=16)

        # 中央大指令
        self.lbl_action = tk.Label(r, text="点击下方按钮开始",
                                   bg=BG, fg=TEXT,
                                   font=("微软雅黑", 46, "bold"))
        self.lbl_action.pack(pady=(26, 6))

        self.lbl_howto = tk.Label(r, text="", bg=BG, fg=ACCENT,
                                  font=("微软雅黑", 19))
        self.lbl_howto.pack(pady=(0, 14))

        self.lbl_count = tk.Label(r, text="", bg=BG, fg=ORANGE,
                                  font=("Microsoft YaHei", 84, "bold"))
        self.lbl_count.pack(pady=(0, 8))

        # 进度条
        self.cvs_bar = tk.Canvas(r, height=16, bg=CARD,
                                 highlightthickness=0)
        self.cvs_bar.pack(fill="x", padx=60, pady=(0, 16))

        # 摄像头预览
        self.cvs_cam = tk.Canvas(r, width=300, height=225, bg="#000",
                                 highlightthickness=0)
        self.cvs_cam.pack()

        # 状态
        self.lbl_status = tk.Label(r, text="", bg=BG, fg=DIM,
                                   font=("微软雅黑", 12))
        self.lbl_status.pack(pady=(10, 4))

        # 进度总览
        self.lbl_prog = tk.Label(r, text="", bg=BG, fg=TEXT, justify="center",
                                 font=("Consolas", 11))
        self.lbl_prog.pack(pady=(0, 10))

        # 按钮
        bf = tk.Frame(r, bg=BG)
        bf.pack(pady=8)
        self.btn_start = tk.Button(
            bf, text="▶  开始采集", bg=GREEN, fg="white",
            activebackground="#27AE60", relief="flat",
            font=("微软雅黑", 17, "bold"), width=16, height=2,
            command=self.start)
        self.btn_start.pack(side="left", padx=8)
        self.btn_next = tk.Button(
            bf, text="跳过这个动作", bg="#2C3E50", fg=TEXT,
            activebackground=ACCENT, relief="flat",
            font=("微软雅黑", 12), width=14, height=2,
            command=self.skip, state="disabled")
        self.btn_next.pack(side="left", padx=8)

    # ---------------- 硬件 ----------------
    def _open_serial(self):
        try:
            self.ser = serial.Serial(self.args.port, self.args.baud,
                                     timeout=0.2)
            self.ser.setRTS(False)
            self.ser.setDTR(False)
            self.lbl_link.config(text=f"● {self.args.port} OK", fg=GREEN)
        except Exception as e:
            self.lbl_link.config(text=f"● 串口失败", fg=RED)

    def _start_cam(self):
        def loop():
            cap = cv2.VideoCapture(self.args.cam, cv2.CAP_DSHOW)
            time.sleep(0.8)
            while True:
                ok, f = cap.read()
                if ok and f is not None:
                    self.frame = f
                else:
                    time.sleep(0.05)
        threading.Thread(target=loop, daemon=True).start()

    def _start_csi(self):
        def loop():
            while True:
                if self.ser is None or not self.ser.is_open:
                    time.sleep(0.5)
                    continue
                try:
                    line = self.ser.readline().decode(
                        "utf-8", errors="ignore").strip()
                except Exception:
                    time.sleep(0.2)
                    continue
                if not line:
                    continue
                p = parse_csi_line(line)
                if p is None:
                    continue
                r, iq = p
                if iq.size < N_SUB * 2:
                    continue
                a = iq.astype(np.float32).reshape(-1, 2)
                amp = np.sqrt(a[:, 0] ** 2 + a[:, 1] ** 2)[:N_SUB]
                with self.lock:
                    if self.recording:
                        self.buf.append(amp)
                        if len(self.buf) > 3000:
                            self.buf = self.buf[-3000:]
        threading.Thread(target=loop, daemon=True).start()

    # ---------------- 流程 ----------------
    def start(self):
        if self.stage != "idle":
            return
        self.btn_start.config(state="disabled")
        self.btn_next.config(state="normal")
        threading.Thread(target=self._run_all, daemon=True).start()

    def skip(self):
        self._skip = True

    def _run_all(self):
        self._skip = False
        for key, name, how in ACTIONS:
            if self._skip:
                break
            n_done = self.saved.get(key, 0)
            while n_done < self.args.reps:
                if self._skip:
                    break
                ok = self._one_trial(key, name, how, n_done + 1)
                if not ok:
                    break
                n_done = self.saved.get(key, 0)
        self.stage = "done"
        self.root.after(0, lambda: self.lbl_action.config(
            text="✅ 全部完成", fg=GREEN))
        self.root.after(0, lambda: self.lbl_howto.config(
            text="数据已保存，可以开始微调"))
        self.root.after(0, lambda: self.btn_start.config(
            text="▶  重新开始", state="normal", bg=ACCENT))

    def _one_trial(self, key, name, how, idx):
        self.current = (key, name, how, idx)
        # 倒计时
        self.stage = "countdown"
        for s in range(self.args.countdown, 0, -1):
            self.root.after(0, lambda n=name, h=how, v=s:
                            self.lbl_action.config(
                                text=f"准备：{n}", fg=TEXT))
            self.root.after(0, lambda h=how:
                            self.lbl_howto.config(text=h))
            self.root.after(0, lambda v=s:
                            self.lbl_count.config(text=str(v)))
            time.sleep(1)
        # 录制
        self.stage = "record"
        with self.lock:
            self.buf = []
            self.recording = True
        self.root.after(0, lambda n=name:
                        self.lbl_action.config(
                            text=f"🔴 {n}", fg=REC))
        self.root.after(0, lambda:
                        self.lbl_howto.config(text="现在开始做动作！"))
        t0 = time.time()
        while time.time() - t0 < self.args.seconds:
            left = self.args.seconds - (time.time() - t0)
            self.root.after(0, lambda l=left:
                            self.lbl_count.config(
                                text=f"{l:.0f}", fg=REC))
            frac = (time.time() - t0) / self.args.seconds
            self.root.after(0, lambda f=frac: self._draw_bar(f))
            time.sleep(0.2)
        with self.lock:
            self.recording = False
            data = list(self.buf)
            self.buf = []

        if len(data) < 200:
            self.root.after(0, lambda:
                            self.lbl_howto.config(
                                text="⚠ 采集失败，帧数不足"))
            return False

        A = np.stack(data).astype(np.float32)
        # 切 200 帧窗口（约 1 秒 @200Hz，取中间）
        if A.shape[0] >= WIN:
            mid = A.shape[0] // 2
            s0 = max(0, min(mid - WIN // 2, A.shape[0] - WIN))
            seg = A[s0:s0 + WIN]
        else:
            return False

        stem = f"{key}_{self.saved.get(key, 0) + 1:02d}"
        np.savez_compressed(os.path.join(OUT, stem + ".npz"),
                            csi=seg, label=key,
                            amp=float(seg.mean()))
        f = self.frame
        if f is not None:
            cv2.imwrite(os.path.join(OUT, stem + ".jpg"), f,
                        [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        self.saved[key] = self.saved.get(key, 0) + 1

        # 进度显示
        self.root.after(0, lambda: self._update_prog())
        self.root.after(0, lambda:
                        self.lbl_count.config(text="✓", fg=GREEN))
        time.sleep(0.6)
        return True

    def _draw_bar(self, frac):
        w = max(200, self.cvs_bar.winfo_width())
        self.cvs_bar.delete("all")
        self.cvs_bar.create_rectangle(0, 0, int(w * frac), 16,
                                      fill=REC, outline="")

    def _update_prog(self):
        parts = []
        for key, name, _ in ACTIONS:
            n = self.saved.get(key, 0)
            mark = "✓" if n >= self.args.reps else " "
            parts.append(f"{name}{mark}{n}/{self.args.reps}")
        self.lbl_prog.config(text="   ".join(parts))

    def tick(self):
        f = self.frame
        if f is not None:
            h, w = f.shape[:2]
            cw, ch = 300, 225
            s = min(cw / w, ch / h)
            small = cv2.resize(f, (int(w * s), int(h * s)))
            small = small[:, :, ::-1]
            from PIL import Image, ImageTk
            img = ImageTk.PhotoImage(Image.fromarray(small))
            self.cvs_cam.delete("all")
            self.cvs_cam.create_image(cw // 2, ch // 2, image=img)
            self._cam_img = img
        # 录制状态
        if self.recording:
            n = len(self.buf)
            self.lbl_status.config(text=f"录制中… 已收 {n} 帧",
                                   fg=REC)
        else:
            self.lbl_status.config(
                text=f"就绪  总采集 {sum(self.saved.values())} 组",
                fg=DIM)
        self.root.after(150, self.tick)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM12")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--seconds", type=float, default=8)
    ap.add_argument("--countdown", type=int, default=4)
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    root = tk.Tk()
    app = App(root, args)

    def on_close():
        try:
            if app.ser:
                app.ser.close()
        except Exception:
            pass
        time.sleep(0.2)
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)
    root.mainloop()


if __name__ == "__main__":
    main()
