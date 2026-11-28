#!/usr/bin/env python3
"""有人 / 无人 语音播报（电脑版）

用途：先在 Windows 上把「有人说你好、无人说再见」跑通；等设备就绪后，
      把 --source 换成 http（指向树莓派 8321）即可复用同一套状态机。

四种状态来源：
  --source demo   自动演示：无人 → 有人 → 无人 循环（用来快速听效果）
  --source keys   手动：按 1 = 有人，0 = 无人，q = 退出
  --source http   读接口：--url http://127.0.0.1:8321/api/state（Pi 或本机看板）
  --source file   读文件：--path some.json，文件内含 {"presence": true/false}

语音：Windows 内置 SAPI（默认 Microsoft Huihui Desktop，zh-CN），无需装任何东西。
   可选 --serve 8322 启动一个极简状态页（手机同网也能看）。
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import queue
import subprocess
import sys
import threading
import time
import urllib.request

LOG_PREFIX = "[presence]"


def log(msg: str) -> None:
    print(f"{LOG_PREFIX} {time.strftime('%H:%M:%S')} {msg}", flush=True)


# ---------------------------------------------------------------- 语音（Windows SAPI）
def list_chinese_voices() -> list[str]:
    ps = (
        "Add-Type -AssemblyName System.Speech;"
        "$s=New-Object System.Speech.Synthesis.SpeechSynthesizer;"
        "$s.GetInstalledVoices() | ForEach-Object { $_.VoiceInfo.Name + '|' + $_.VoiceInfo.Culture }"
    )
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps],
            capture_output=True, text=True, timeout=20,
        )
        rows = []
        for line in (out.stdout or "").splitlines():
            if "|" in line:
                name, culture = line.split("|", 1)
                if culture.strip().lower().startswith("zh"):
                    rows.append(name.strip())
        return rows
    except Exception:
        return []


def speak_windows(text: str, voice: str, rate: int) -> bool:
    """用 PowerShell + SAPI 说话。文本走 base64，规避引号/中文转义问题。"""
    b64 = base64.b64encode(text.encode("utf-8")).decode("ascii")
    ps = (
        "Add-Type -AssemblyName System.Speech;"
        "$s=New-Object System.Speech.Synthesis.SpeechSynthesizer;"
        f"$s.Rate={max(-10, min(10, rate))};"
        f"try {{ $s.SelectVoice('{voice}') }} catch {{}};"
        f"$t=[Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('{b64}'));"
        "$s.Speak($t);"
    )
    try:
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps],
            capture_output=True, timeout=40,
        )
        return r.returncode == 0
    except Exception as e:
        log(f"SAPI 调用异常: {type(e).__name__}: {e}")
        return False


# ---------------------------------------------------------------- 状态源
class Debouncer:
    def __init__(self, stable_sec: float) -> None:
        self.stable_sec = stable_sec
        self.candidate: bool | None = None
        self.since = 0.0
        self.committed: bool | None = None

    def update(self, value: bool | None, now: float) -> bool | None:
        if value is None:
            return None
        if self.candidate is None or value != self.candidate:
            self.candidate = value
            self.since = now
            return None
        if self.committed is None:
            if now - self.since >= self.stable_sec:
                self.committed = value
                log(f"初始状态 = {'有人' if value else '无人'}（不播报）")
            return None
        if value != self.committed and now - self.since >= self.stable_sec:
            self.committed = value
            return value
        return None


def state_from_http(url: str, timeout: float = 2.0) -> bool | None:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            d = json.loads(r.read().decode("utf-8", "replace"))
        v = d.get("presence") if isinstance(d, dict) else None
        return None if v is None else bool(v)
    except Exception:
        return None


def state_from_file(path: str) -> bool | None:
    try:
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        v = d.get("presence") if isinstance(d, dict) else None
        return None if v is None else bool(v)
    except Exception:
        return None


# ---------------------------------------------------------------- 极简状态页
def start_server(port: int, shared: dict) -> None:
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    PAGE = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>守望 · 有人/无人</title>
<style>
 body{margin:0;min-height:100vh;display:flex;flex-direction:column;align-items:center;
      justify-content:center;background:#0b1220;color:#eaf0ff;
      font-family:system-ui,"Microsoft YaHei",sans-serif}
 #st{font-size:26vw;font-weight:900;line-height:1;letter-spacing:.05em}
 .on{color:#4ade80}.off{color:#64748b}
 #sub{margin-top:18px;font-size:15px;color:#94a3b8}
 .btns{margin-top:28px;display:flex;gap:14px}
 button{font-size:17px;padding:14px 26px;border-radius:14px;border:1px solid #334155;
        background:#111a2e;color:#eaf0ff}
 button:active{transform:scale(.97)}
</style></head><body>
<div id="st" class="off">无人</div>
<div id="sub">守望 · 只做有人/无人</div>
<div class="btns">
  <button onclick="setp(1)">模拟有人</button>
  <button onclick="setp(0)">模拟无人</button>
</div>
<script>
async function poll(){
  try{const r=await fetch('/api/state',{cache:'no-store'});const d=await r.json();
    const on=!!d.presence;const el=document.getElementById('st');
    el.textContent=on?'有人':'无人';el.className=on?'on':'off';
    document.getElementById('sub').textContent='守望 · 最后更新 '+new Date().toLocaleTimeString();
  }catch(e){}
}
function setp(v){fetch('/set?p='+v).then(poll);}
setInterval(poll,1000);poll();
</script></body></html>"""

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):  # 静音访问日志
            return

        def do_GET(self):
            if self.path.startswith("/api/state"):
                body = json.dumps({
                    "presence": shared.get("presence"),
                    "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "source": "pc-demo",
                }, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path.startswith("/set"):
                q = self.path.split("?", 1)[-1]
                for kv in q.split("&"):
                    if kv.startswith("p="):
                        shared["presence"] = kv[2:] in ("1", "true", "True")
                        shared["manual"] = True
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.end_headers()
                self.wfile.write(b"ok")
                return
            body = PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("0.0.0.0", port), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    log(f"状态页已启动: http://127.0.0.1:{port}/  （同网手机可用 http://<本机IP>:{port}/）")


# ---------------------------------------------------------------- 主流程
def main() -> int:
    ap = argparse.ArgumentParser(description="有人/无人 语音播报（电脑版）")
    ap.add_argument("--source", choices=["demo", "keys", "http", "file"], default="demo")
    ap.add_argument("--url", default="http://127.0.0.1:8321/api/state")
    ap.add_argument("--path", default="")
    ap.add_argument("--poll", type=float, default=0.5)
    ap.add_argument("--stable", type=float, default=1.5, help="状态需稳定多久才认定（秒）")
    ap.add_argument("--cooldown", type=float, default=5.0, help="两次播报最小间隔（秒）")
    ap.add_argument("--hello", default="你好")
    ap.add_argument("--bye", default="再见")
    ap.add_argument("--voice", default="")
    ap.add_argument("--rate", type=int, default=0, help="SAPI 语速 -10..10，0 为正常")
    ap.add_argument("--serve", type=int, default=0, help="启动状态页端口（0=不启动）")
    ap.add_argument("--demo-dwell", type=float, default=6.0, help="演示时每种状态持续秒数")
    ap.add_argument("--quiet", action="store_true", help="只打印不发声（自测用）")
    args = ap.parse_args()

    voices = list_chinese_voices()
    voice = args.voice or (voices[0] if voices else "")
    log(f"状态源 = {args.source} | 中文语音 = {voices or '未检测到'} | 选用 = {voice or '(默认)'}")
    if not voices and not args.quiet:
        log("警告：没有检测到中文语音包，中文可能读不准（设置→时间和语言→语音 里添加）")

    shared: dict = {"presence": None, "manual": False}
    if args.serve:
        start_server(args.serve, shared)

    deb = Debouncer(args.stable)
    last = 0.0
    manual: bool | None = None

    # Windows 下 select() 不能用于控制台，改用后台线程读 stdin
    key_q: "queue.Queue[str]" = queue.Queue()
    if args.source == "keys":
        log("手动模式：按 1 = 有人，0 = 无人，q = 退出（回车生效）")

        def _reader() -> None:
            try:
                for line in sys.stdin:
                    key_q.put(line.strip())
            except Exception:
                pass

        threading.Thread(target=_reader, daemon=True).start()

    t0 = time.time()
    try:
        while True:
            now = time.time()

            # --- 取状态 ---
            if args.source == "demo":
                phase = int((now - t0) // args.demo_dwell)
                present = (phase % 2 == 1)  # 无人 → 有人 → 无人 …
                if args.serve:
                    shared["presence"] = present
            elif args.source == "http":
                present = state_from_http(args.url, timeout=max(1.0, args.poll * 2))
                if args.serve:
                    shared["presence"] = present
            elif args.source == "file":
                present = state_from_file(args.path)
                if args.serve:
                    shared["presence"] = present
            else:  # keys
                present = manual
                if args.serve:
                    shared["presence"] = present

            if args.serve and shared.get("manual") and shared.get("presence") is not None:
                present = shared["presence"]

            changed = deb.update(present, now)
            if changed is not None:
                text = args.hello if changed else args.bye
                if now - last < args.cooldown:
                    log(f"冷却中，跳过 '{text}'")
                else:
                    if args.quiet:
                        ok = True
                    else:
                        ok = speak_windows(text, voice, args.rate)
                    last = now
                    log(f"{'有人' if changed else '无人'} → 说 '{text}'  ({'成功' if ok else '失败'})")

            if args.source == "keys":
                try:
                    while True:
                        line = key_q.get_nowait()
                        if line == "q":
                            log("收到 q，退出")
                            return 0
                        if line in ("0", "1"):
                            manual = (line == "1")
                            log(f"手动置为 {'有人' if manual else '无人'}")
                except queue.Empty:
                    pass
            time.sleep(args.poll)
    except KeyboardInterrupt:
        log("已停止")
    return 0


if __name__ == "__main__":
    sys.exit(main())
