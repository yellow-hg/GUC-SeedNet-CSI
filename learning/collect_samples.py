# -*- coding: utf-8 -*-
"""collect_samples.py —— 在线样本池：只存 128 维嵌入 + 元数据，不存原始 CSI。

用法：
  echo '{"embedding":[...128...],"pred":3,"conf":0.97,"room":"P1","seg_id":"p1_walk_001",
         "model_version":"v3","votes":3,"abstain":false}' | python collect_samples.py --stdin
  python collect_samples.py --stats
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from common import (CFG, POOL, append_rows, ensure_dirs, load_npz, load_pool,
                    log, now_ts, pool_files, read_json, sha1, today, write_json)

DEDUP = POOL.parent / "dedup_hash.json"
KEYS = ["emb", "pred", "conf", "ts", "room", "model_version", "votes",
        "abstain", "seg_id", "sample_hash"]


def record(embedding, pred, conf, seg_id, room="unknown", model_version="unknown",
           votes=1, abstain=False, ts=None):
    ensure_dirs()
    emb = np.asarray(embedding, dtype=np.float32).ravel()
    if emb.size != 128:
        raise ValueError(f"embedding must be 128-D, got {emb.size}")
    h = sha1(np.round(emb, 3), str(seg_id))
    seen = read_json(DEDUP, {}) or {}
    if h in seen:
        return "duplicate"
    seen[h] = today()
    write_json(DEDUP, seen)

    rows = {
        "emb": emb.reshape(1, -1),
        "pred": np.array([int(pred)]),
        "conf": np.array([float(conf)]),
        "ts": np.array([float(ts if ts is not None else now_ts())]),
        "room": np.array([str(room)]),
        "model_version": np.array([str(model_version)]),
        "votes": np.array([int(votes)]),
        "abstain": np.array([bool(abstain)]),
        "seg_id": np.array([str(seg_id)]),
        "sample_hash": np.array([h]),
    }
    path = POOL / f"{today()}.npz"
    append_rows(path, rows)
    evict()
    return "stored"


def evict(capacity: int | None = None):
    capacity = capacity or CFG["capacity"]
    drops = 0
    while True:
        files = pool_files()
        total = sum(int(load_npz(f)["emb"].shape[0]) for f in files)
        if total <= capacity or not files:
            break
        oldest = files[0]
        d = load_npz(oldest)
        n = d["emb"].shape[0]
        if total - n >= capacity or len(files) == 1:
            oldest.unlink()
            drops += n
        else:
            keep = n - (total - capacity)
            from common import save_npz
            save_npz(oldest, **{k: v[-keep:] for k, v in d.items()})
            drops += n - keep
            break
    return drops


def stats():
    pool = load_pool()
    if not pool:
        log("pool empty")
        return {"windows": 0}
    conf = pool["conf"]
    out = {
        "windows": int(conf.size),
        "days": len(pool_files()),
        "rooms": {str(k): int(v) for k, v in zip(*np.unique(pool["room"], return_counts=True))},
        "conf_mean": float(conf.mean()),
        "reject_rate": float(pool["abstain"].mean()) if "abstain" in pool else 0.0,
        "auto_eligible": int(((conf >= CFG["conf_auto"]) & (pool["votes"] >= CFG["votes_auto"])).sum()),
        "to_label": int(((conf < CFG["conf_low"]) | pool["abstain"]).sum()),
        "versions": {str(k): int(v) for k, v in zip(*np.unique(pool["model_version"], return_counts=True))},
    }
    log(json.dumps(out, ensure_ascii=False))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="在线样本池（只存嵌入+元数据）")
    ap.add_argument("--stdin", action="store_true", help="从 stdin 读 JSONL")
    ap.add_argument("--input", help="JSONL 文件路径")
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--evict", action="store_true")
    a = ap.parse_args(argv)
    if a.stats:
        stats()
        return 0
    if a.evict:
        log(f"evicted {evict()} windows")
        return 0
    n = {"stored": 0, "duplicate": 0}
    stream = sys.stdin if a.stdin else open(a.input, encoding="utf-8") if a.input else None
    if stream is None:
        ap.print_help()
        return 2
    for line in stream:
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        n[record(r["embedding"], r["pred"], r["conf"], r.get("seg_id", "unknown"),
                 r.get("room", "unknown"), r.get("model_version", "unknown"),
                 int(r.get("votes", 1)), bool(r.get("abstain", False)), r.get("ts"))] += 1
    log(f"done: {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
