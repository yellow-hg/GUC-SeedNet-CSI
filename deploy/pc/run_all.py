#!/usr/bin/env python3
"""守望 · 一键启动全部服务（自守护）。

四个进程，任一崩溃自动重启，并把日志写到 data/logs/：
  1. api        看板 + /api/state   (8321)
  2. inference  CSI 推理            (COM12, ONNX)
  3. logger     有人/无人事件记录   -> data/presence/*.jsonl
  4. voice      语音播报            (你好 / 再见)
"""
from __future__ import annotations

import os
import subprocess
import sys
import time

PY = r"F:\newwork\.venv-gpu\Scripts\python.exe"
BASE = r"F:\newwork"
SEED = os.path.join(BASE, "watchman_seed")
PC = os.path.join(BASE, "deploy", "pc")
LOGS = os.path.join(SEED, "data", "logs")
os.makedirs(LOGS, exist_ok=True)

SERVICES = [
    ("api", SEED, [PY, "-X", "utf8", "-u", "-m", "uvicorn", "seed_api:app", "--host", "0.0.0.0", "--port", "8321"]),
    ("inference", PC, [PY, "-X", "utf8", "-u", "supervise_inference.py"]),
    ("logger", PC, [PY, "-X", "utf8", "-u", "presence_logger.py"]),
    ("voice", PC, [PY, "-X", "utf8", "-u", "presence_announce_pc.py",
                   "--source", "http", "--url", "http://127.0.0.1:8321/api/state",
                   "--stable", "2.5", "--cooldown", "8"]),
]


def log(msg: str) -> None:
    print(f"[all] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def main() -> int:
    procs: dict[str, tuple[subprocess.Popen, float, object]] = {}
    handles = {}

    def spawn(name: str, cwd: str, cmd: list[str]) -> None:
        fh = open(os.path.join(LOGS, f"{name}.log"), "a", encoding="utf-8", buffering=1)
        handles[name] = fh
        p = subprocess.Popen(cmd, cwd=cwd, stdout=fh, stderr=subprocess.STDOUT)
        procs[name] = (p, time.time(), fh)
        log(f"启动 {name} pid={p.pid}")

    for name, cwd, cmd in SERVICES:
        spawn(name, cwd, cmd)

    try:
        while True:
            time.sleep(3)
            for name, cwd, cmd in SERVICES:
                p, t0, fh = procs[name]
                rc = p.poll()
                if rc is None:
                    continue
                ran = time.time() - t0
                log(f"{name} 退出 rc={rc}（运行 {ran/60:.1f} 分钟），5 秒后重启")
                time.sleep(5)
                spawn(name, cwd, cmd)
    except KeyboardInterrupt:
        log("收到中断，停止全部服务")
        for name, (p, _, fh) in procs.items():
            try:
                p.terminate()
            except Exception:
                pass
        return 0


if __name__ == "__main__":
    sys.exit(main())
