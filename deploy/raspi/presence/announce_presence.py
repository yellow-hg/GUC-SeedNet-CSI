#!/usr/bin/env python3
"""有人/无人 语音播报守护进程。

规则：
  稳定检测到「有人」→ 播一句招呼语（默认"你好"）
  稳定检测到「无人」→ 播一句告别语（默认"再见"）

设计要点：
  * 只关心 presence 字段，不关心动作分类（本阶段只做有人/无人）。
  * 去抖：状态必须连续保持 --stable 秒才认定变化，避免边界抖动反复播报。
  * 冷却：两次播报至少间隔 --cooldown 秒。
  * 音频后端依次尝试：预生成 wav(aplay/paplay/mpg123) → espeak-ng → espeak → pico2wave → flite。
    全部不可用时只记日志、不退出（服务保持存活，等装了喇叭/引擎自动恢复）。
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request

LOG_PREFIX = "[announce]"


def log(msg: str) -> None:
    print(f"{LOG_PREFIX} {time.strftime('%H:%M:%S')} {msg}", flush=True)


def http_state(url: str, timeout: float) -> dict | None:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8", "replace"))
    except Exception as e:  # 网络/JSON 失败都只记一次，不刷屏
        log(f"读取状态失败: {type(e).__name__}: {e}")
        return None


def which(name: str) -> str | None:
    return shutil.which(name)


def play_file(path: str) -> bool:
    if not path or not os.path.exists(path):
        return False
    for cmd in (["aplay", "-q", path], ["paplay", path], ["mpg123", "-q", path]):
        if which(cmd[0]):
            try:
                if subprocess.run(cmd, capture_output=True, timeout=25).returncode == 0:
                    return True
            except Exception:
                continue
    return False


def speak(text: str, lang: str, rate: int) -> bool:
    """依次尝试可用的 TTS 后端。"""
    if not text:
        return False
    if which("espeak-ng"):
        try:
            if subprocess.run(
                ["espeak-ng", "-v", lang, "-s", str(rate), text],
                capture_output=True, timeout=25,
            ).returncode == 0:
                return True
        except Exception:
            pass
    if which("espeak"):
        try:
            if subprocess.run(
                ["espeak", "-v", lang, "-s", str(rate), text],
                capture_output=True, timeout=25,
            ).returncode == 0:
                return True
        except Exception:
            pass
    if which("pico2wave") and which("aplay"):
        tmp = "/tmp/_announce_tts.wav"
        try:
            if subprocess.run(
                ["pico2wave", "-l", "zh-CN", "-w", tmp, text],
                capture_output=True, timeout=25,
            ).returncode == 0 and play_file(tmp):
                return True
        except Exception:
            pass
    if which("flite"):
        try:
            if subprocess.run(["flite", "-t", text], capture_output=True, timeout=25).returncode == 0:
                return True
        except Exception:
            pass
    return False


class Debouncer:
    """把「瞬时读数」变成「稳定状态」。"""

    def __init__(self, stable_sec: float) -> None:
        self.stable_sec = stable_sec
        self.candidate: bool | None = None
        self.since = 0.0
        self.committed: bool | None = None

    def update(self, value: bool | None, now: float) -> bool | None:
        """返回本次新确认的状态（None 表示没有变化）。"""
        if value is None:
            return None
        if self.candidate is None or value != self.candidate:
            self.candidate = value
            self.since = now
            return None
        if self.committed is None:
            # 首次确认，不播报（避免启动瞬间就喊一句）
            if now - self.since >= self.stable_sec:
                self.committed = value
                log(f"初始状态={'(有人)' if value else '(无人)'}，不播报")
            return None
        if value != self.committed and now - self.since >= self.stable_sec:
            self.committed = value
            return value
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description="有人/无人 语音播报")
    ap.add_argument("--url", default="http://127.0.0.1:8321/api/state", help="状态接口")
    ap.add_argument("--poll", type=float, default=0.5, help="轮询间隔秒")
    ap.add_argument("--stable", type=float, default=2.0, help="状态需稳定多久才认定（秒）")
    ap.add_argument("--cooldown", type=float, default=6.0, help="两次播报最小间隔（秒）")
    ap.add_argument("--hello", default="你好", help="有人时说的话")
    ap.add_argument("--bye", default="再见", help="无人时说的话")
    ap.add_argument("--hello-wav", default="", help="可选：有人时播放的 wav（优先于 TTS）")
    ap.add_argument("--bye-wav", default="", help="可选：无人时播放的 wav")
    ap.add_argument("--lang", default="zh", help="TTS 语音：zh / cmn / en")
    ap.add_argument("--rate", type=int, default=150, help="语速")
    ap.add_argument("--quiet-hours", default="", help="免打扰时段，如 23:00-07:00（留空=全天）")
    args = ap.parse_args()

    log(f"启动：{args.url} poll={args.poll}s stable={args.stable}s cooldown={args.cooldown}s "
        f"hello='{args.hello}' bye='{args.bye}'")

    engines = [n for n in ("espeak-ng", "espeak", "pico2wave", "flite") if which(n)]
    players = [n for n in ("aplay", "paplay", "mpg123") if which(n)]
    log(f"TTS 引擎: {engines or '无'} | 播放器: {players or '无'}")
    if not engines and not players:
        log("警告：没有任何 TTS/播放器，只会写日志（可 apt install espeak-ng）")

    deb = Debouncer(args.stable)
    last_announce = 0.0
    quiet_skip_logged = False

    def in_quiet_hours(now_struct: time.struct_time) -> bool:
        if not args.quiet_hours or "-" not in args.quiet_hours:
            return False
        try:
            a, b = args.quiet_hours.split("-", 1)
            h1, m1 = [int(x) for x in a.split(":")]
            h2, m2 = [int(x) for x in b.split(":")]
        except Exception:
            return False
        cur = now_struct.tm_hour * 60 + now_struct.tm_min
        start, end = h1 * 60 + m1, h2 * 60 + m2
        return (start <= cur < end) if start <= end else (cur >= start or cur < end)

    while True:
        try:
            st = http_state(args.url, timeout=max(1.0, args.poll * 2))
            now = time.time()
            present = None
            if isinstance(st, dict):
                v = st.get("presence")
                if isinstance(v, bool):
                    present = v
                elif v is not None:
                    present = bool(v)
            changed = deb.update(present, now)

            if changed is not None:
                text = args.hello if changed else args.bye
                wav = args.hello_wav if changed else args.bye_wav
                now_struct = time.localtime(now)
                if in_quiet_hours(now_struct):
                    if not quiet_skip_logged:
                        log(f"处于免打扰时段 {args.quiet_hours}，跳过播报")
                        quiet_skip_logged = True
                elif now - last_announce < args.cooldown:
                    log(f"冷却中（{now - last_announce:.1f}s < {args.cooldown}s），跳过 '{text}'")
                else:
                    quiet_skip_logged = False
                    ok = play_file(wav) if wav else False
                    how = "wav" if ok else "tts"
                    if not ok:
                        ok = speak(text, args.lang, args.rate)
                    last_announce = now
                    log(f"{'有人' if changed else '无人'} → 播报 '{text}' "
                        f"（{how}，{'成功' if ok else '失败'}）")
        except KeyboardInterrupt:
            log("收到退出信号")
            return 0
        except Exception as e:
            log(f"主循环异常: {type(e).__name__}: {e}")
        time.sleep(args.poll)


if __name__ == "__main__":
    sys.exit(main())
