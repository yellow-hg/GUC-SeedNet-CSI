#!/usr/bin/env python3
"""推理守护：serial_live 崩溃/串口掉线时自动重启（带退避）。

CH343 在长时间运行后偶发 USB 掉线（ClearCommError），单靠 serial_live 自己
不会重连。本守护在外层循环拉起它，掉线后等 10 秒重试，连续失败则退避到 60 秒。
"""
from __future__ import annotations

import os
import subprocess
import sys
import time

TOOLS = r"F:\newwork\csi_firmware\tools"
PY = r"F:\newwork\.venv-gpu\Scripts\python.exe"

CMD = [
    PY, "-X", "utf8", "serial_live.py",
    "--backend", "onnx",
    "--port", os.environ.get("WATCHMAN_PORT", "COM12"),
    "--stride", "3",
    "--onnx", "raw/seednet_final.onnx",
    "--head", "raw/onsite_head_super.npz",
    "--baseline", "raw/amp_baseline.json",
]


def log(msg: str) -> None:
    print(f"[supervisor] {time.strftime('%Y-%m-%d %H:%M:%S')} {msg}", flush=True)


def main() -> int:
    failures = 0
    while True:
        log(f"启动推理: {' '.join(CMD[-8:])}")
        t0 = time.time()
        try:
            rc = subprocess.call(CMD, cwd=TOOLS)
        except KeyboardInterrupt:
            log("收到中断，退出")
            return 0
        except Exception as e:
            log(f"启动失败: {type(e).__name__}: {e}")
            rc = -1

        ran = time.time() - t0
        if ran > 300:
            failures = 0
        else:
            failures += 1

        wait = 10 if failures < 3 else 60
        log(f"推理退出 rc={rc}（本次运行 {ran/60:.1f} 分钟，连续短命 {failures} 次），{wait} 秒后重启")
        time.sleep(wait)


if __name__ == "__main__":
    sys.exit(main())
