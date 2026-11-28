# -*- coding: utf-8 -*-
r"""
下载 LOS/NLOS 数据集（精选子集）

从 GitHub raw 直接下载 .dat 文件，绕过大仓库克隆。

子集设计：
    3 个环境 (E1/E2/E3) × 4 个受试者 × 12 种活动 × 1 个 C × 3 个试次
    = 432 个文件，约 110 MB

用法: python download_losnlos.py
"""
import sys
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import urllib.request

BASE = ("https://raw.githubusercontent.com/lcsig/"
        "Dataset-for-Wi-Fi-based-human-activity-recognition-in-LOS-and-"
        "NLOS-indoor-environments/master/DAT")
OUT = r"F:\newwork\refs\LOSNLOS_DAT"

# 每个环境的受试者编号
SUBJECTS = {
    "E1": [1, 2, 3, 4],
    "E2": [11, 12, 13, 14],
    "E3": [21, 22, 23, 24],
}
ACTIVITIES = list(range(1, 13))     # A01-A12
CS = [1]                            # 只用 C01
TRIALS = [1, 2, 3]                  # T01-T03


def url_of(env, s, c, a, t):
    name = f"{env}_S{s:02d}_C{c:02d}_A{a:02d}_T{t:02d}.dat"
    return f"{BASE}/{env}/{name}", name


def fetch(job):
    url, name, env = job
    path = os.path.join(OUT, env, name)
    if os.path.exists(path) and os.path.getsize(path) > 1000:
        return ("skip", name, os.path.getsize(path))
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
        if len(data) < 1000:
            return ("empty", name, len(data))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(data)
        return ("ok", name, len(data))
    except Exception as e:
        return ("fail", name, str(e)[:50])


def main():
    jobs = []
    for env, subs in SUBJECTS.items():
        for s in subs:
            for c in CS:
                for a in ACTIVITIES:
                    for t in TRIALS:
                        u, n = url_of(env, s, c, a, t)
                        jobs.append((u, n, env))

    print(f"计划下载 {len(jobs)} 个文件")
    print(f"输出目录 {OUT}")
    os.makedirs(OUT, exist_ok=True)

    ok = skip = fail = 0
    total_bytes = 0
    t0 = time.time()
    done = 0

    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = {ex.submit(fetch, j): j for j in jobs}
        for fut in as_completed(futs):
            status, name, info = fut.result()
            done += 1
            if status == "ok":
                ok += 1
                total_bytes += info
            elif status == "skip":
                skip += 1
                total_bytes += info
            else:
                fail += 1
                if fail <= 8:
                    print(f"  ⚠ {name}: {info}")
            if done % 50 == 0:
                print(f"  进度 {done}/{len(jobs)}  "
                      f"成功 {ok} 跳过 {skip} 失败 {fail}  "
                      f"{total_bytes/1e6:.1f} MB  "
                      f"{time.time()-t0:.0f}s")

    print()
    print("=" * 60)
    print(f"完成：成功 {ok}  跳过 {skip}  失败 {fail}")
    print(f"总大小 {total_bytes/1e6:.1f} MB  用时 {time.time()-t0:.0f}s")
    for env in SUBJECTS:
        d = os.path.join(OUT, env)
        if os.path.isdir(d):
            fs = os.listdir(d)
            sz = sum(os.path.getsize(os.path.join(d, f)) for f in fs)
            print(f"  {env}: {len(fs)} 个文件  {sz/1e6:.1f} MB")
    print("=" * 60)


if __name__ == "__main__":
    main()
