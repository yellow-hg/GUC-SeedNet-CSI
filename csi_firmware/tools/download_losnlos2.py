# -*- coding: utf-8 -*-
r"""
下载 LOS/NLOS 数据集 —— 按真实文件列表智能取样

1. 先用 GitHub API 拿到 E1/E2/E3 的完整文件列表
2. 按 (活动, C) 分组，每组取前 N 个试次
3. 保证 12 种活动都有覆盖
4. 并行下载

用法: python download_losnlos2.py --trials 2
"""
import sys
import os
import json
import time
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import urllib.request

API = ("https://api.github.com/repos/lcsig/"
       "Dataset-for-Wi-Fi-based-human-activity-recognition-in-LOS-and-"
       "NLOS-indoor-environments/contents/DAT")
RAW = ("https://raw.githubusercontent.com/lcsig/"
       "Dataset-for-Wi-Fi-based-human-activity-recognition-in-LOS-and-"
       "NLOS-indoor-environments/master/DAT")
OUT = r"F:\newwork\refs\LOSNLOS_DAT"
CACHE = os.path.join(OUT, "_filelist.json")


def get_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=90) as r:
        return json.loads(r.read().decode("utf-8"))


def fetch_list(env):
    return [(env, it["name"], it["size"]) for it in get_json(f"{API}/{env}")
            if it["name"].endswith(".dat")]


def download(job):
    env, name, size = job
    path = os.path.join(OUT, env, name)
    if os.path.exists(path) and os.path.getsize(path) > 1000:
        return ("skip", name, 0)
    try:
        req = urllib.request.Request(f"{RAW}/{env}/{name}",
                                     headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=90) as r:
            data = r.read()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(data)
        return ("ok", name, len(data))
    except Exception as e:
        return ("fail", name, str(e)[:40])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=2,
                    help="每个 (受试者,活动,C) 组合取多少试次")
    ap.add_argument("--subjects", type=int, default=4)
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)

    # ---------- 取文件列表 ----------
    if os.path.exists(CACHE):
        print(f"从缓存读取文件列表")
        with open(CACHE, encoding="utf-8") as f:
            listing = json.load(f)
    else:
        print("获取文件列表…")
        listing = {}
        for env in ("E1", "E2", "E3"):
            t0 = time.time()
            lst = fetch_list(env)
            listing[env] = lst
            print(f"  {env}: {len(lst)} 个文件 ({time.time()-t0:.0f}s)")
        with open(CACHE, "w", encoding="utf-8") as f:
            json.dump(listing, f)

    # ---------- 智能取样 ----------
    jobs = []
    for env, lst in listing.items():
        groups = defaultdict(list)
        for e, name, size in lst:
            parts = name.replace(".dat", "").split("_")
            if len(parts) != 5:
                continue
            s, c, a, t = parts[1], parts[2], parts[3], parts[4]
            groups[(s, a, c)].append((t, name, size))
        # 每个 (受试者, 活动, C) 组取前 trials 个
        subj_ok = 0
        for (s, a, c), items in sorted(groups.items()):
            if subj_ok is not None:
                pass
            items.sort()
            for t, name, size in items[:args.trials]:
                jobs.append((env, name, size))
        # 限制受试者数
        env_jobs = [j for j in jobs if j[0] == env]
        subs = sorted(set(n.split("_")[1] for _, n, _ in env_jobs))
        if len(subs) > args.subjects:
            keep = set(subs[:args.subjects])
            jobs = [j for j in jobs
                    if j[0] != env or j[1].split("_")[1] in keep]

    print(f"\n计划下载 {len(jobs)} 个文件 "
          f"（约 {sum(j[2] for j in jobs)/1e6:.1f} MB）")

    # ---------- 下载 ----------
    ok = skip = fail = 0
    nbytes = 0
    t0 = time.time()
    done = 0
    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(download, j) for j in jobs]
        for fut in as_completed(futs):
            st, name, info = fut.result()
            done += 1
            if st == "ok":
                ok += 1
                nbytes += info
            elif st == "skip":
                skip += 1
            else:
                fail += 1
                if fail <= 5:
                    print(f"  ⚠ {name}: {info}")
            if done % 100 == 0:
                print(f"  {done}/{len(jobs)}  成功{ok} 跳过{skip} "
                      f"失败{fail}  {nbytes/1e6:.1f}MB  {time.time()-t0:.0f}s")

    print(f"\n完成：成功 {ok} 跳过 {skip} 失败 {fail}  "
          f"{nbytes/1e6:.1f} MB  {time.time()-t0:.0f}s")
    for env in ("E1", "E2", "E3"):
        d = os.path.join(OUT, env)
        if os.path.isdir(d):
            fs = [f for f in os.listdir(d) if f.endswith(".dat")]
            acts = sorted(set(f.split("_")[3] for f in fs))
            subs = sorted(set(f.split("_")[1] for f in fs))
            print(f"  {env}: {len(fs)} 文件  活动 {len(acts)} 种  "
                  f"受试者 {len(subs)} 人")


if __name__ == "__main__":
    main()
