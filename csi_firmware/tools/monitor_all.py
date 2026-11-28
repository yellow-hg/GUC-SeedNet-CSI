# -*- coding: utf-8 -*-
r"""
守望 · 综合监控台

一屏看全部：
    · 摄像头实时画面（看自己姿态）
    · CSI 幅度 / 基线 / 比值（物理存在检测）
    · 九类概率（CNN 动作识别）
    · 一键标注保存（建带真值标签的数据集）

用法:
    python monitor_all.py --port COM12
"""
import sys
import os
import time
import json
import threading
import argparse
from collections import deque, Counter

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import tkinter as tk
from tkinter import ttk
import serial
import cv2
import torch

from csi_io import parse_csi_line
from unified_dataset import csibench_norm, UNIFIED_CN, N_CLASS, WIN, N_SUB
from cnn_model import CSICNN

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

BASELINE_PATH = r"F:\newwork\csi_firmware\tools\raw\amp_baseline.json"
SAVE_DIR = r"F:\newwork\csi_firmware\tools\raw\labeled"
RATIO_EMPTY = 0.88
FALL_THRESHOLD = 0.75
WIN_SEC = 2.0

# 可标注的动作
LABELS = [
    ("empty", "无人"), ("sit", "坐着"), ("stand", "站立"),
    ("walk", "行走"), ("wave", "挥手"), ("jump", "跳跃"),
    ("squat", "蹲下"), ("turn", "转身"), ("run", "跑步"),
    ("fall", "跌倒"),
]


# ============================================================
# 读串口
# ============================================================
class CSIReader(threading.Thread):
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
            amp = np.sqrt(a[:, 0] ** 2 + a[:, 1] ** 2)[:N_SUB]
            self.buf.append((time.time(), amp, r))
            self.stats["n"] += 1
        try:
            ser.close()
        except Exception:
            pass


# ============================================================
# 读摄像头
# ============================================================
class CamReader(threading.Thread):
    def __init__(self, idx, store, stop):
        super().__init__(daemon=True)
        self.idx, self.store, self.stop = idx, store, stop

    def run(self):
        cap = cv2.VideoCapture(self.idx, cv2.CAP_DSHOW)
        time.sleep(0.8)
        while not self.stop.is_set():
            ok, f = cap.read()
            if ok and f is not None:
                self.store["frame"] = f
            else:
                time.sleep(0.05)
        try:
            cap.release()
        except Exception:
            pass


class Monitor:
    def __init__(self, root, args):
        self.root = root
        self.args = args
        self.buf = deque(maxlen=6000)
        self.stats = {"n": 0, "err": None}
        self.cam = {"frame": None}
        self.stop = threading.Event()

        self.amp_base = 7.627
        self.amp_base_note = "默认"
        try:
            if os.path.exists(BASELINE_PATH):
                with open(BASELINE_PATH, encoding="utf-8") as f:
                    bl = json.load(f)
                self.amp_base = float(bl["amp_mean"])
                self.amp_base_note = bl.get("ts", "")
        except Exception:
            pass

        # 模型
        self.net = None
        self.T = 0.65
        self._load_model()

        self.probs = None
        self.pred = "—"
        self.conf = 0.0
        self.gate = "—"
        self.ratio = 0.0
        self.amp_now = 0.0
        self.mad_now = 0.0
        self.hist = deque(maxlen=5)
        self.saved = Counter()

        os.makedirs(SAVE_DIR, exist_ok=True)

        self._build()
        CSIReader(args.port, args.baud, self.buf, self.stats,
                  self.stop).start()
        CamReader(args.cam, self.cam, self.stop).start()
        self.root.after(100, self.tick)

    # ---------------- 模型 ----------------
    def _load_model(self):
        for p in ("raw/cnn_instruct.pth", "raw/cnn_onsite.pth",
                  "raw/cnn_v3_cal.pth", "raw/cnn_v3.pth"):
            if not os.path.exists(p):
                continue
            try:
                ck = torch.load(p, map_location="cpu", weights_only=False)
                sd = ck["state"]
                ncls = sd["head_act.weight"].shape[0]
                ndom = 9
                for k, v in sd.items():
                    if ("domain_head" in k and k.endswith("weight")
                            and v.dim() == 2 and v.shape[1] == 64):
                        ndom = v.shape[0]
                net = CSICNN(n_sub=N_SUB, window=WIN, n_class=ncls,
                             n_domain=ndom)
                net.load_state_dict(sd)
                net.eval()
                self.net = net
                self.T = float(ck.get("temperature", 0.65))
                self.model_path = p
                print(f"✅ 模型 {p}  T={self.T:.2f}")
                return
            except Exception as e:
                print(f"⚠ {p} 加载失败: {e}")
        self.model_path = None

    # ---------------- UI ----------------
    def _build(self):
        r = self.root
        r.title("守望 · 综合监控台")
        r.geometry("1340x820")
        r.configure(bg=BG)

        # 顶栏
        top = tk.Frame(r, bg=CARD, height=54)
        top.pack(fill="x")
        top.pack_propagate(False)
        tk.Label(top, text="守望 · 综合监控台", bg=CARD, fg=ACCENT,
                 font=("微软雅黑", 16, "bold")).pack(side="left", padx=18)
        self.lbl_link = tk.Label(top, text="● 连接中…", bg=CARD, fg=ORANGE,
                                 font=("Consolas", 11))
        self.lbl_link.pack(side="right", padx=18)
        self.lbl_model = tk.Label(
            top, text=f"模型 {os.path.basename(getattr(self,'model_path',None) or '无')}",
            bg=CARD, fg=DIM, font=("Consolas", 10))
        self.lbl_model.pack(side="right", padx=12)

        body = tk.Frame(r, bg=BG)
        body.pack(fill="both", expand=True, padx=10, pady=8)

        # ---- 左：摄像头 ----
        left = tk.Frame(body, bg=CARD)
        left.pack(side="left", fill="both", expand=False, padx=(0, 8))
        tk.Label(left, text="摄像头（真值）", bg=CARD, fg=DIM,
                 font=("微软雅黑", 10)).pack(anchor="w", padx=10, pady=(8, 2))
        self.cvs_cam = tk.Canvas(left, width=560, height=420,
                                 bg="#000000", highlightthickness=0)
        self.cvs_cam.pack(padx=10, pady=(0, 10))

        # ---- 右：数据 ----
        right = tk.Frame(body, bg=BG)
        right.pack(side="left", fill="both", expand=True)

        # 闸门卡片
        c1 = tk.Frame(right, bg=CARD)
        c1.pack(fill="x", pady=(0, 8))
        tk.Label(c1, text="① 幅度闸门（物理存在检测）", bg=CARD, fg=DIM,
                 font=("微软雅黑", 10)).pack(anchor="w", padx=12, pady=(8, 2))
        row = tk.Frame(c1, bg=CARD)
        row.pack(fill="x", padx=12, pady=(0, 8))
        self.lbl_gate = tk.Label(row, text="—", bg=CARD, fg=TEXT,
                                 font=("微软雅黑", 26, "bold"))
        self.lbl_gate.pack(side="left")
        info = tk.Frame(row, bg=CARD)
        info.pack(side="left", padx=20)
        self.lbl_amp = tk.Label(info, text="幅度 —", bg=CARD, fg=TEXT,
                                font=("Consolas", 12))
        self.lbl_amp.pack(anchor="w")
        self.lbl_ratio = tk.Label(info, text="比值 —", bg=CARD, fg=TEXT,
                                  font=("Consolas", 12))
        self.lbl_ratio.pack(anchor="w")
        self.lbl_mad = tk.Label(info, text="MAD —", bg=CARD, fg=TEXT,
                                font=("Consolas", 12))
        self.lbl_mad.pack(anchor="w")

        # CNN 卡片
        c2 = tk.Frame(right, bg=CARD)
        c2.pack(fill="both", expand=True, pady=(0, 8))
        head = tk.Frame(c2, bg=CARD)
        head.pack(fill="x", padx=12, pady=(8, 2))
        tk.Label(head, text="② CNN 动作识别", bg=CARD, fg=DIM,
                 font=("微软雅黑", 10)).pack(side="left")
        self.lbl_pred = tk.Label(head, text="—", bg=CARD, fg=TEXT,
                                 font=("微软雅黑", 18, "bold"))
        self.lbl_pred.pack(side="right")
        self.cvs_prob = tk.Canvas(c2, bg=CARD, highlightthickness=0,
                                  height=250)
        self.cvs_prob.pack(fill="both", expand=True, padx=12, pady=(0, 10))

        # 波形卡片
        c3 = tk.Frame(right, bg=CARD, height=130)
        c3.pack(fill="x")
        c3.pack_propagate(False)
        tk.Label(c3, text="CSI 幅度波形（最近 10 秒）", bg=CARD, fg=DIM,
                 font=("微软雅黑", 10)).pack(anchor="w", padx=12, pady=(6, 0))
        self.cvs_wave = tk.Canvas(c3, bg=CARD, highlightthickness=0)
        self.cvs_wave.pack(fill="both", expand=True, padx=12, pady=(0, 8))

        # 底部：标注按钮
        bottom = tk.Frame(r, bg=CARD, height=84)
        bottom.pack(fill="x", side="bottom")
        bottom.pack_propagate(False)
        tk.Label(bottom, text="一键标注保存：", bg=CARD, fg=DIM,
                 font=("微软雅黑", 11)).pack(side="left", padx=(16, 8))
        self.btn_map = {}
        for key, name in LABELS:
            b = tk.Button(bottom, text=name, bg="#2C3E50", fg=TEXT,
                          activebackground=ACCENT, relief="flat",
                          font=("微软雅黑", 10), width=6, height=2,
                          command=lambda k=key, n=name: self._save(k, n))
            b.pack(side="left", padx=3, pady=14)
            self.btn_map[key] = b
        self.lbl_saved = tk.Label(bottom, text="已存 0", bg=CARD, fg=GREEN,
                                  font=("Consolas", 11))
        self.lbl_saved.pack(side="right", padx=16)

    # ---------------- 主循环 ----------------
    def tick(self):
        try:
            self._update()
        except Exception as e:
            print("tick:", e)
        self.root.after(120, self.tick)

    def _recent_csi(self, sec=WIN_SEC):
        if not self.buf:
            return None, None
        t_end = self.buf[-1][0]
        arr = [(t, a) for t, a, _ in self.buf if t >= t_end - sec * 1.4]
        if len(arr) < 30:
            return None, None
        ts = np.array([a[0] for a in arr])
        A = np.stack([a[1] for a in arr]).astype(np.float32)
        # 重采样到 200 帧 / 2 秒 = 100Hz
        grid = np.linspace(ts[-1] - sec, ts[-1], WIN)
        out = np.empty((WIN, A.shape[1]), dtype=np.float32)
        for k in range(A.shape[1]):
            out[:, k] = np.interp(grid, ts, A[:, k])
        return out, len(arr) / (ts[-1] - ts[0] + 1e-9)

    def _update(self):
        if self.stats["err"]:
            self.lbl_link.config(text="● 串口失败", fg=RED)
            return
        self.lbl_link.config(text=f"● 已连接  帧 {self.stats['n']}", fg=GREEN)

        # 摄像头
        f = self.cam.get("frame")
        if f is not None:
            h, w = f.shape[:2]
            cw, ch = 560, 420
            s = min(cw / w, ch / h)
            nw, nh = int(w * s), int(h * s)
            small = cv2.resize(f, (nw, nh))
            if len(small.shape) == 3:
                small = small[:, :, ::-1]
            from PIL import Image, ImageTk
            img = ImageTk.PhotoImage(Image.fromarray(small))
            self.cvs_cam.delete("all")
            self.cvs_cam.create_image(cw // 2, ch // 2, image=img)
            self._cam_img = img      # 保持引用

        # CSI
        seg, fps = self._recent_csi()
        if seg is None:
            return

        amp = float(seg.mean())
        self.amp_now = amp
        x = csibench_norm(seg)
        mad = float(np.abs(np.diff(x, axis=0)).mean())
        self.mad_now = mad
        ratio = amp / max(self.amp_base, 1e-6)
        self.ratio = ratio

        self.lbl_amp.config(text=f"幅度 {amp:.2f}（基线 {self.amp_base:.2f}）")
        self.lbl_ratio.config(text=f"比值 {ratio:.3f}")
        self.lbl_mad.config(text=f"MAD  {mad:.5f}")

        if ratio >= RATIO_EMPTY:
            self.gate = "无人"
            self.lbl_gate.config(text="无人", fg=GREEN)
            self.lbl_pred.config(text="—（无人）", fg=DIM)
            self.probs = None
            self._draw_wave()
            self._draw_prob()
            return

        self.gate = "有人"
        self.lbl_gate.config(text="有人", fg=ORANGE)

        # CNN
        if self.net is None:
            return
        t = torch.from_numpy(x).unsqueeze(0).unsqueeze(0).permute(0, 1, 3, 2)
        with torch.no_grad():
            prob = torch.softmax(self.net(t)["act"] / self.T, 1)[0].numpy()
        self.probs = prob
        i = int(prob.argmax())
        conf = float(prob[i])
        FALL = UNIFIED_CN.index("跌倒")
        if i == FALL and conf < FALL_THRESHOLD:
            p2 = prob.copy()
            p2[FALL] = -1
            i = int(p2.argmax())
            conf = float(p2[i])
        # 平滑
        self.hist.append(i)
        shown = Counter(self.hist).most_common(1)[0][0]
        self.pred = UNIFIED_CN[shown]
        self.conf = conf
        col = GREEN if conf >= 0.6 else (ORANGE if conf >= 0.35 else RED)
        self.lbl_pred.config(text=f"{self.pred}  {conf*100:.0f}%", fg=col)

        self._draw_prob()
        self._draw_wave()

    def _draw_prob(self):
        w = self.cvs_prob.winfo_width()
        h = self.cvs_prob.winfo_height()
        if w < 60 or h < 60:
            return
        self.cvs_prob.delete("all")
        n = len(UNIFIED_CN)
        bh = max(12, h // n - 5)
        for i in range(n):
            y = 2 + i * (bh + 5)
            v = float(self.probs[i]) if self.probs is not None else 0.0
            self.cvs_prob.create_text(4, y + bh // 2, anchor="w",
                                      text=UNIFIED_CN[i], fill=TEXT,
                                      font=("微软雅黑", 9))
            x0 = 56
            bw = int((w - 130) * v)
            if bw > 0:
                self.cvs_prob.create_rectangle(
                    x0, y, x0 + bw, y + bh, fill=ACCENT, outline="")
            self.cvs_prob.create_text(w - 8, y + bh // 2, anchor="e",
                                      text=f"{v*100:4.1f}%", fill=DIM,
                                      font=("Consolas", 9))

    def _draw_wave(self):
        w = self.cvs_wave.winfo_width()
        h = self.cvs_wave.winfo_height()
        if w < 60 or h < 40 or not self.buf:
            return
        self.cvs_wave.delete("all")
        t_end = self.buf[-1][0]
        pts = [(t, a.mean()) for t, a, _ in self.buf
               if t >= t_end - 10]
        if len(pts) < 5:
            return
        v = np.array([p[1] for p in pts])
        vmin, vmax = v.min(), v.max()
        rng = max(vmax - vmin, 1e-3)
        coords = []
        for i, (_, yv) in enumerate(pts):
            px = 4 + int(i / max(1, len(pts) - 1) * (w - 12))
            py = 6 + int((1 - (yv - vmin) / rng) * (h - 22))
            coords += [px, py]
        if len(coords) >= 4:
            self.cvs_wave.create_line(*coords, fill=ACCENT, width=1)
        # 基线参考线
        if self.amp_base > 0 and vmin <= self.amp_base <= vmax:
            by = 6 + int((1 - (self.amp_base - vmin) / rng) * (h - 22))
            self.cvs_wave.create_line(4, by, w - 8, by,
                                      fill=ORANGE, dash=(3, 3))
        self.cvs_wave.create_text(6, h - 8, anchor="w",
                                  text=f"{vmin:.2f} ~ {vmax:.2f}",
                                  fill=DIM, font=("Consolas", 9))

    # ---------------- 标注保存 ----------------
    def _save(self, key, name):
        seg, fps = self._recent_csi()
        if seg is None:
            self.lbl_saved.config(text="无 CSI 数据", fg=RED)
            return
        f = self.cam.get("frame")
        ts = time.strftime("%H%M%S")
        n = self.saved[key] + 1
        base = f"{key}_{n:03d}_{ts}"
        np.savez_compressed(os.path.join(SAVE_DIR, base + ".npz"),
                            csi=seg, label=key, amp=self.amp_now,
                            mad=self.mad_now, ratio=self.ratio)
        if f is not None:
            cv2.imwrite(os.path.join(SAVE_DIR, base + ".jpg"), f,
                        [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        self.saved[key] += 1
        total = sum(self.saved.values())
        self.lbl_saved.config(text=f"已存 {total}", fg=GREEN)
        print(f"保存 {base}  amp={self.amp_now:.2f}  "
              f"ratio={self.ratio:.3f}  mad={self.mad_now:.5f}")

    def close(self):
        self.stop.set()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM12")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--cam", type=int, default=0)
    args = ap.parse_args()

    torch.set_num_threads(8)
    root = tk.Tk()
    app = Monitor(root, args)

    def on_close():
        app.close()
        time.sleep(0.2)
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)
    root.mainloop()


if __name__ == "__main__":
    main()
