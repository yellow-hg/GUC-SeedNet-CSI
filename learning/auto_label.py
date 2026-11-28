# -*- coding: utf-8 -*-
"""auto_label.py —— 高置信自动标注 + 低置信入人工队列（主动学习）。

规则：
  自动：conf >= 0.95 且 votes >= 3（三票一致），且该样本由"上一个稳定版"
        模型产生（model_version == registry.current 且 != 正在训练的候选版本）。
  待标注：conf < 0.5 或拒识。
  其余：并入 uncertain（不参与训练，等下一轮决策）。

产出：data/train_pool/auto_YYYY-MM-DD.npz、data/to_label/queue_YYYY-MM-DD.jsonl、
      data/train_pool/auto_manifest.json（记录模型版本，避免自我循环）。
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from common import (CFG, DATA, TRAIN_POOL, TO_LABEL, ensure_dirs, load_pool,
                    log, read_json, save_npz, today, write_json)

REGISTRY = DATA / "model_registry.json"
MANIFEST = TRAIN_POOL / "auto_manifest.json"
POOL_KEYS = ["emb", "pred", "conf", "ts", "room", "model_version", "votes",
             "abstain", "seg_id", "sample_hash"]


def current_version() -> str:
    reg = read_json(REGISTRY, {}) or {}
    return str(reg.get("current", "unknown"))


def label(dry_run=False) -> dict:
    ensure_dirs()
    pool = load_pool()
    if not pool or "emb" not in pool:
        log("pool empty")
        return {"auto": 0, "to_label": 0, "uncertain": 0}
    cur = current_version()
    conf = pool["conf"]
    votes = pool["votes"]
    abst = pool["abstain"]
    version_ok = pool["model_version"] == cur
    auto_m = (conf >= CFG["conf_auto"]) & (votes >= CFG["votes_auto"]) & version_ok & (~abst)
    low_m = (conf < CFG["conf_low"]) | abst
    auto_m &= ~low_m
    unc_m = ~(auto_m | low_m)

    auto_idx = np.where(auto_m)[0]
    low_idx = np.where(low_m)[0]
    out = {"window": today(), "current_model": cur,
           "auto": int(auto_idx.size), "to_label": int(low_idx.size),
           "uncertain": int(unc_m.sum()), "skipped_version_mismatch": int((~version_ok).sum())}

    if not dry_run and auto_idx.size:
        rows = {k: pool[k][auto_idx] for k in POOL_KEYS if k in pool}
        rows["label"] = pool["pred"][auto_idx].astype(np.int64)
        rows["source"] = np.array(["auto"] * auto_idx.size)
        rows["weight"] = np.full(auto_idx.size, CFG["auto_weight"], dtype=np.float32)
        rows["labeled_by_model"] = np.array([cur] * auto_idx.size)
        path = TRAIN_POOL / f"auto_{today()}.npz"
        save_npz(path, **rows)
        man = read_json(MANIFEST, {"batches": []}) or {"batches": []}
        man["batches"].append({"file": path.name, "n": int(auto_idx.size),
                               "labeled_by_model": cur, "date": today()})
        write_json(MANIFEST, man)
        log(f"auto-labelled {auto_idx.size} -> {path.name}")

    if not dry_run and low_idx.size:
        q = TO_LABEL / f"queue_{today()}.jsonl"
        with open(q, "w", encoding="utf-8") as f:
            for i in low_idx:
                f.write(json.dumps({
                    "sample_hash": str(pool["sample_hash"][i]),
                    "seg_id": str(pool["seg_id"][i]),
                    "pred": int(pool["pred"][i]),
                    "conf": round(float(pool["conf"][i]), 4),
                    "room": str(pool["room"][i]),
                    "model_version": str(pool["model_version"][i]),
                }, ensure_ascii=False) + "\n")
        log(f"queued {low_idx.size} for human labelling -> {q.name}")

    log(json.dumps(out, ensure_ascii=False))
    return out


def add_human_labels(jsonl_path: str, labeler: str = "human"):
    """人工确认后写回训练池（source=human，权重 1.0）。"""
    ensure_dirs()
    rows = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        return 0
    out = {k: [] for k in ("emb", "label", "source", "weight", "seg_id", "room", "labeled_by")}
    pool = load_pool()
    index = {str(h): i for i, h in enumerate(pool.get("sample_hash", []))}
    for r in rows:
        i = index.get(str(r.get("sample_hash")))
        if i is None or "label" not in r:
            continue
        out["emb"].append(pool["emb"][i]); out["label"].append(int(r["label"]))
        out["source"].append("human"); out["weight"].append(1.0)
        out["seg_id"].append(str(pool["seg_id"][i])); out["room"].append(str(pool["room"][i]))
        out["labeled_by"].append(labeler)
    if not out["label"]:
        return 0
    save_npz(TRAIN_POOL / f"human_{today()}.npz",
             emb=np.stack(out["emb"]).astype(np.float32),
             label=np.array(out["label"], np.int64),
             source=np.array(out["source"]), weight=np.array(out["weight"], np.float32),
             seg_id=np.array(out["seg_id"]), room=np.array(out["room"]),
             labeled_by=np.array(out["labeled_by"]))
    log(f"human labels added: {len(out['label'])}")
    return len(out["label"])


def main(argv=None):
    ap = argparse.ArgumentParser(description="自动/半自动标注")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--human-labels", help="人工确认后的 JSONL（含 sample_hash 与 label）")
    a = ap.parse_args(argv)
    if a.human_labels:
        add_human_labels(a.human_labels)
        return 0
    if a.run or a.dry_run:
        label(dry_run=a.dry_run)
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
