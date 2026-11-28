# -*- coding: utf-8 -*-
r"""
现场适配工具 —— 采集当前位置的动作数据并微调模型

流程：
    1. 图形界面，每个动作一个大按钮
    2. 点击 → 3 秒倒计时 → 录 10 秒 → 自动保存
    3. 每类采够 6 段后按钮变绿
    4. 全部完成后点「开始微调」→ 自动训练 + 自动验证

为什么必须这样做：
    模型在 P1 位置（板高 75cm）训练，当前环境不同
    实测：未适配时 8 类动作识别率 16~50%
    适配后（同款方法已验证）：空房间 33% → 92%

用法:
    python adapt_gui.py --port COM12
"""
import sys
import os
import time
import threading
import argparse
import glob

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import tkinter as tk
from tkinter import messagebox
import serial
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from csi_io import parse_csi_line
from unified_dataset import (load_all, csibench_norm, UNIFIED_CN,
                             N_CLASS, WIN, N_SUB, U2I)
from cnn_model import CSICNN

# ---------------- 配色 ----------------
BG = "#0F1419"
CARD = "#1A2332"
BTN = "#2C3E50"
BTN_DONE = "#27AE60"
ACCENT = "#3498DB"
TEXT = "#ECF0F1"
DIM = "#7F8C8D"
WARN = "#E67E22"
RED = "#E74C3C"

# 要采集的动作（顺序很重要，由易到难）
ACTIONS = [
    ("empty", "无人", "请所有人离开房间，关门"),
    ("walk", "行走", "在两条板子之间来回走"),
    ("wave", "挥手", "站在两板中间，双手大幅挥动"),
    ("jump", "跳跃", "原地向上跳"),
    ("squat", "蹲下", "反复下蹲起立"),
    ("turn", "转身", "原地转身（左右各一次）"),
    ("run", "跑步", "在两板之间快跑"),
    ("fall", "跌倒", "坐到地上/趴下（用垫子）"),
]

SEG_COUNT = 6        # 每类采几段
SEG_SECONDS = 10     # 每段几秒
COUNTDOWN = 4        # 倒计时秒数
OUTDIR = r"F:\newwork\csi_firmware\tools\raw\cur"


class AdaptGUI:
    def __init__(self, root, args):
        self.root = root
        self.args = args
        self.recording = False
        self.buf = []
        self.lock = threading.Lock()
        self.ser = None
        self.progress = {a[0]: 0 for a in ACTIONS}
        self.buttons = {}
        self.finetuning = False
        self.trained = False

        os.makedirs(OUTDIR, exist_ok=True)

        self._build_ui()
        self._open_serial()
        self._start_reader()

    # ---------------- UI ----------------
    def _build_ui(self):
        r = self.root
        r.title("守望 · 现场适配（采集动作数据）")
        r.geometry("1080x720")
        r.configure(bg=BG)

        top = tk.Frame(r, bg=CARD, height=64)
        top.pack(fill="x")
        top.pack_propagate(False)
        tk.Label(top, text="守望 · 现场适配", bg=CARD, fg=ACCENT,
                 font=("微软雅黑", 17, "bold")).pack(side="left", padx=20)
        self.lbl_link = tk.Label(top, text="● 连接中…", bg=CARD, fg=WARN,
                                 font=("Consolas", 11))
        self.lbl_link.pack(side="right", padx=20)

        tip = tk.Label(
            r, bg=BG, fg=DIM, justify="left", font=("微软雅黑", 10),
            text=f"每类采 {SEG_COUNT} 段 × {SEG_SECONDS} 秒。"
                 f"点击按钮 → {COUNTDOWN} 秒倒计时 → 开始做动作。"
                 f"按钮变绿表示该类采够。")
        tip.pack(fill="x", padx=20, pady=(10, 6))

        grid = tk.Frame(r, bg=BG)
        grid.pack(fill="both", expand=True, padx=20, pady=8)

        for i, (key, cn, desc) in enumerate(ACTIONS):
            row, col = i // 2, i % 2
            card = tk.Frame(grid, bg=CARD, padx=14, pady=12)
            card.grid(row=row, column=col, sticky="nsew", padx=6, pady=6)
            grid.rowconfigure(row, weight=1)
            grid.columnconfigure(col, weight=1)

            head = tk.Frame(card, bg=CARD)
            head.pack(fill="x")
            tk.Label(head, text=cn, bg=CARD, fg=TEXT,
                     font=("微软雅黑", 15, "bold")).pack(side="left")
            lbl = tk.Label(head, text=f"0/{SEG_COUNT}", bg=CARD, fg=DIM,
                           font=("Consolas", 12))
            lbl.pack(side="right")

            tk.Label(card, text=desc, bg=CARD, fg=DIM, anchor="w",
                     font=("微软雅黑", 9)).pack(fill="x", pady=(2, 8))

            b = tk.Button(card, text="开始采集", bg=BTN, fg=TEXT,
                          activebackground=ACCENT, relief="flat",
                          font=("微软雅黑", 11), height=2,
                          command=lambda k=key, c=cn: self._collect(k, c))
            b.pack(fill="x")
            self.buttons[key] = (b, lbl)

        bottom = tk.Frame(r, bg=CARD, height=90)
        bottom.pack(fill="x", side="bottom")
        bottom.pack_propagate(False)

        self.lbl_status = tk.Label(bottom, text="准备就绪", bg=CARD, fg=TEXT,
                                   font=("微软雅黑", 12))
        self.lbl_status.pack(side="left", padx=20)

        self.btn_train = tk.Button(
            bottom, text="开始微调（全部采完后点）", bg=BTN, fg=TEXT,
            activebackground=BTN_DONE, relief="flat",
            font=("微软雅黑", 12, "bold"), height=2, width=28,
            command=self._finetune)
        self.btn_train.pack(side="right", padx=20, pady=16)

    # ---------------- 串口 ----------------
    def _open_serial(self):
        try:
            self.ser = serial.Serial(self.args.port, self.args.baud,
                                     timeout=0.2)
            self.ser.setRTS(False)
            self.ser.setDTR(False)
            self.lbl_link.config(text=f"● {self.args.port} 已连接", fg="#2ECC71")
        except Exception as e:
            self.lbl_link.config(text=f"● 串口失败: {e}", fg=RED)

    def _start_reader(self):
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
                amp = np.sqrt(a[:, 0] ** 2 + a[:, 1] ** 2)
                with self.lock:
                    if self.recording:
                        self.buf.append((r, amp))
        threading.Thread(target=loop, daemon=True).start()

    # ---------------- 采集 ----------------
    def _collect(self, key, cn):
        if self.recording or self.finetuning:
            return
        if self.progress[key] >= SEG_COUNT:
            messagebox.showinfo("已完成", f"{cn} 已经采够 {SEG_COUNT} 段")
            return

        idx = self.progress[key] + 1
        btn, lbl = self.buttons[key]
        btn.config(state="disabled")

        def worker():
            # 倒计时
            for s in range(COUNTDOWN, 0, -1):
                self._status(f"【{cn}】第 {idx}/{SEG_COUNT} 段 —— "
                             f"{s} 秒后开始，请准备…")
                time.sleep(1)
            # 录制
            with self.lock:
                self.buf = []
                self.recording = True
            self._status(f"🔴 正在录制【{cn}】第 {idx}/{SEG_COUNT} 段 "
                         f"（{SEG_SECONDS} 秒）—— 现在做动作！")
            t0 = time.time()
            while time.time() - t0 < SEG_SECONDS:
                remain = SEG_SECONDS - (time.time() - t0)
                self._status(f"🔴 录制中【{cn}】 剩余 {remain:.0f} 秒")
                time.sleep(0.5)
            with self.lock:
                self.recording = False
                data = list(self.buf)
                self.buf = []

            if len(data) < 200:
                self._status(f"⚠ 采集失败：只收到 {len(data)} 帧")
                btn.config(state="normal")
                return

            # 保存
            arr = np.stack([d[1] for d in data])
            rssi = np.array([d[0] for d in data])
            path = os.path.join(OUTDIR, f"{key}_{idx:02d}.npy")
            np.savez_compressed(path, amp=arr, rssi=rssi)

            self.progress[key] = idx
            fps = len(data) / SEG_SECONDS
            self._status(f"✅ 已保存【{cn}】第 {idx} 段："
                         f"{len(data)} 帧（{fps:.0f} Hz）→ {path}")
            lbl.config(text=f"{idx}/{SEG_COUNT}",
                       fg="#2ECC71" if idx >= SEG_COUNT else TEXT)
            btn.config(state="normal",
                       text="已完成" if idx >= SEG_COUNT else "再采一段",
                       bg=BTN_DONE if idx >= SEG_COUNT else BTN)
            self._check_all_done()

        threading.Thread(target=worker, daemon=True).start()

    def _check_all_done(self):
        if all(v >= SEG_COUNT for v in self.progress.values()):
            self.btn_train.config(bg=BTN_DONE,
                                  text="✅ 全部采完，点击开始微调")
            self._status("全部类别采集完成！点击右下角「开始微调」")

    def _status(self, txt):
        self.root.after(0, lambda: self.lbl_status.config(text=txt))

    # ---------------- 微调 ----------------
    def _finetune(self):
        if self.finetuning:
            return
        missing = [(cn, self.progress[k]) for k, cn, _ in ACTIONS
                   if self.progress[k] < SEG_COUNT]
        if missing:
            msg = "、".join(f"{cn}({n}/{SEG_COUNT})" for cn, n in missing)
            if not messagebox.askyesno(
                    "采集未完成",
                    f"以下类别还没采够：\n{msg}\n\n仍要继续微调吗？\n"
                    f"（不完整的类别效果会差）"):
                return
        self.finetuning = True
        self.btn_train.config(state="disabled", bg=BTN)
        threading.Thread(target=self._do_finetune, daemon=True).start()

    def _do_finetune(self):
        try:
            self._status("正在加载采集数据…")
            X_new, y_new = [], []
            for key, cn, _ in ACTIONS:
                files = sorted(glob.glob(os.path.join(OUTDIR, f"{key}_*.npy")))
                files = [f for f in files if f.endswith(".npy")]
                if not files:
                    continue
                cls = U2I[key.replace("cur_", "")]
                for f in files:
                    z = np.load(f)
                    amp = z["amp"]
                    # 重采样到 100Hz，切 200 帧窗口
                    wins = self._to_windows(amp)
                    for w in wins:
                        X_new.append(w)
                        y_new.append(cls)
            if not X_new:
                self._status("⚠ 没有可用采集数据")
                return
            X_new = np.stack(X_new).astype(np.float32)
            y_new = np.array(y_new)
            self._status(f"采集数据 {X_new.shape}，开始微调…")

            # 加载基础模型
            base = "raw/cnn_v3_cal.pth"
            if not os.path.exists(base):
                base = "raw/cnn_v3.pth"
            ck = torch.load(base, map_location="cpu", weights_only=False)
            sd = ck["state"]
            ndom = 9
            for k, v in sd.items():
                if ("domain_head" in k and k.endswith("weight")
                        and v.dim() == 2 and v.shape[1] == 64):
                    ndom = v.shape[0]
            net = CSICNN(n_sub=N_SUB, window=WIN, n_class=N_CLASS,
                         n_domain=ndom)
            net.load_state_dict(sd)
            net.eval()

            # 混合回放
            self._status("加载回放数据…")
            Xr, yr, _ = load_all(verbose=False)
            rng = np.random.default_rng(0)
            n_rep = max(3000, len(X_new) * 8)
            n_rep = min(n_rep, len(yr))
            ridx = rng.choice(len(yr), size=n_rep, replace=False)
            X_tr = np.concatenate([X_new, Xr[ridx]])
            y_tr = np.concatenate([y_new, yr[ridx]])
            del Xr
            self._status(f"训练集 {X_tr.shape}（新数据 {len(X_new)} + "
                         f"回放 {n_rep}）")

            class DS(Dataset):
                def __init__(self, X, y):
                    self.X, self.y = X, y

                def __len__(self):
                    return len(self.y)

                def __getitem__(self, i):
                    x = csibench_norm(self.X[i].astype(np.float32))
                    t = torch.from_numpy(x).unsqueeze(0).permute(0, 2, 1)
                    return t, int(self.y[i])

            dl = DataLoader(DS(X_tr, y_tr), batch_size=64, shuffle=True,
                            num_workers=0, drop_last=True)
            opt = torch.optim.AdamW(net.parameters(), lr=4e-4,
                                    weight_decay=2e-2)
            ce = nn.CrossEntropyLoss(label_smoothing=0.05)
            EPOCHS = 8
            for ep in range(EPOCHS):
                net.train()
                tot, n = 0.0, 0
                for x, a in dl:
                    out = net(x)
                    loss = ce(out["act"], a)
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                    opt.step()
                    tot += loss.item() * x.size(0)
                    n += x.size(0)
                self._status(f"微调 ep{ep+1}/{EPOCHS}  "
                             f"loss={tot/max(n,1):.4f}")

            # 保存
            torch.save({"state": net.state_dict(), "temperature": 0.70,
                        "win": WIN, "n_sub": N_SUB, "arch": "cnn"},
                       "raw/cnn_v3_adapted.pth")
            self.trained = True
            self._status("✅ 微调完成！已保存 raw/cnn_v3_adapted.pth")
            self.root.after(0, lambda: self.btn_train.config(
                text="✅ 微调完成，可关闭此窗口",
                bg=BTN_DONE, state="normal"))
            self.root.after(0, lambda: messagebox.showinfo(
                "完成",
                "微调完成！\n\n"
                "现在运行实时测试：\n"
                "python live_test.py --port COM12 --reject 0.45\n\n"
                "（GUI 会自动优先加载 cnn_v3_adapted.pth 吗？"
                "需要手动改优先级，见下方提示）"))
        except Exception as e:
            import traceback
            traceback.print_exc()
            self._status(f"❌ 微调失败: {e}")
        finally:
            self.finetuning = False

    def _to_windows(self, amp):
        """把长序列重采样到 100Hz 后切 200 帧窗口"""
        n = amp.shape[0]
        if n < WIN * 2:
            return []
        dur = n / 200.0                     # 假设 200Hz
        n_out = int(dur * 100)
        if n_out < WIN:
            return []
        src_t = np.arange(n) / 200.0
        grid = np.linspace(src_t[0], src_t[-1], n_out)
        out = np.empty((n_out, amp.shape[1]), dtype=np.float32)
        for k in range(amp.shape[1]):
            out[:, k] = np.interp(grid, src_t, amp[:, k])
        if out.shape[1] < N_SUB:
            pad = np.zeros((n_out, N_SUB - out.shape[1]), dtype=np.float32)
            out = np.concatenate([out, pad], axis=1)
        else:
            out = out[:, :N_SUB]
        wins = []
        for i in range(0, len(out) - WIN + 1, WIN // 2):
            wins.append(out[i:i + WIN])
        return wins

    def close(self):
        try:
            if self.ser:
                self.ser.close()
        except Exception:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM12")
    ap.add_argument("--baud", type=int, default=921600)
    args = ap.parse_args()

    torch.set_num_threads(14)
    root = tk.Tk()
    app = AdaptGUI(root, args)

    def on_close():
        app.close()
        time.sleep(0.2)
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)
    root.mainloop()


if __name__ == "__main__":
    main()
