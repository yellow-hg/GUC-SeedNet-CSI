#!/usr/bin/env python3
"""有人/无人 事件记录器 —— 一切"日报/异常/习惯学习"的数据底座。

每 2 秒读一次 /api/state，只在**状态变化**时写事件，另外每 60 秒写一条在场心跳。

产出：watchman_seed/data/presence/YYYY-MM-DD.jsonl
  事件行：{"t":"2026-11-28T15:33:17","type":"enter|leave","presence":true,"amp":6.85,"ratio":0.75}
  心跳行：{"t":"...","type":"sample","presence":true,"amp":6.85,"ratio":0.75}

设计：
  * 断线不影响：接口挂了就跳过本轮，恢复后继续（不会伪造数据）。
  * 只追加，不改写历史。
  * 状态需稳定 --stable 秒才落事件，避免边界抖动刷屏。
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request

DAY = time.strftime("%Y-%m-%d")


def log(msg: str) -> None:
    print(f"[logger] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def fetch(url: str, timeout: float) -> dict | None:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8", "replace"))
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description="有人/无人 事件记录")
    ap.add_argument("--url", default="http://127.0.0.1:8321/api/state")
    ap.add_argument("--out", default=r"F:\newwork\watchman_seed\data\presence")
    ap.add_argument("--poll", type=float, default=2.0)
    ap.add_argument("--stable", type=float, default=3.0, help="状态稳定多久才落事件（秒）")
    ap.add_argument("--heartbeat", type=float, default=60.0, help="在场心跳间隔（秒）")
    ap.add_argument("--stale", type=float, default=30.0, help="状态时间戳超过多少秒视为过期（不记录）")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    log(f"记录到 {args.out}  接口={args.url}  poll={args.poll}s stable={args.stable}s")

    cur: bool | None = None          # 已确认状态
    cand: bool | None = None
    cand_since = 0.0
    last_hb = 0.0
    last_stale_log = 0.0
    day = DAY
    fails = 0

    def append(rec: dict) -> None:
        nonlocal day
        d = time.strftime("%Y-%m-%d")
        if d != day:
            day = d
            log(f"跨日 -> {day}")
        path = os.path.join(args.out, f"{d}.jsonl")
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    while True:
        now = time.time()
        st = fetch(args.url, timeout=max(1.0, args.poll * 2))
        if st is None:
            fails += 1
            if fails in (1, 10, 100):
                log(f"接口不可达（第 {fails} 次），继续重试")
            time.sleep(args.poll)
            continue
        if fails:
            log(f"接口恢复（累计失败 {fails} 次）")
            fails = 0

        # 过期状态不采信：串口掉线后接口仍返回很久以前的状态，记下来会污染历史
        ts_str = st.get("ts")
        if ts_str:
            try:
                age = now - time.mktime(time.strptime(ts_str, "%Y-%m-%dT%H:%M:%S"))
            except Exception:
                age = 0.0
            if age > args.stale:
                if now - last_stale_log > 60:
                    last_stale_log = now
                    log(f"状态已过期 {age/60:.1f} 分钟（{ts_str}），跳过不记录——检查串口/推理")
                time.sleep(args.poll)
                continue

        v = st.get("presence")
        amp = st.get("amp_mean")
        ratio = st.get("ratio")
        present = None if v is None else bool(v)

        if present is not None:
            if cand is None or present != cand:
                cand, cand_since = present, now
            elif cur is None and now - cand_since >= args.stable:
                cur = present
                append({"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "type": "init",
                        "presence": cur, "amp": amp, "ratio": ratio})
                log(f"初始状态 = {'有人' if cur else '无人'}（已记录）")
            elif cur is not None and present != cur and now - cand_since >= args.stable:
                cur = present
                append({"t": time.strftime("%Y-%m-%dT%H:%M:%S"),
                        "type": "enter" if cur else "leave",
                        "presence": cur, "amp": amp, "ratio": ratio})
                log(f"{'有人' if cur else '无人'}（已记录）")

        if now - last_hb >= args.heartbeat and cur is not None:
            last_hb = now
            append({"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "type": "sample",
                    "presence": cur, "amp": amp, "ratio": ratio})

        time.sleep(args.poll)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        log("已停止")
