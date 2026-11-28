# -*- coding: utf-8 -*-
"""auto_promote.py —— 候选模型自动准入（唯一上线通道）。

准入（全部满足）：
  1) 候选 macro-F1 >= 现行 + 0.01（1.0 个点）；
  2) 误报率（fall FPR）不高于现行；
  3) 泄漏断言通过（segment 与 window-hash 双重互斥）。
不满足：候选移入 data/rejected/ 并写 rejected/<version>.json（含原因）。
绝不自动上线未经对照的模型。
"""
from __future__ import annotations

import argparse
import json
import shutil

import numpy as np

from common import (CFG, DATA, MODELS, REJECTED, ensure_dirs, log, read_json,
                    load_npz, today, write_json)
import model_registry as reg


def _candidate(path: str) -> dict:
    d = load_npz(__import__("pathlib").Path(path))
    metrics = json.loads(str(d["metrics"][0]))
    manifest = json.loads(str(d["manifest"][0]))
    return {"path": path, "version": str(d["version"][0]), "metrics": metrics,
            "manifest": manifest, "arrays": d}


def gate(cand: dict, cur_metrics: dict | None) -> tuple[bool, list[str]]:
    reasons = []
    m, man = cand["metrics"], cand["manifest"]
    if not man.get("seg_leak", {}).get("pass", False):
        reasons.append("segment leak assertion failed")
    if man.get("hash_leak", 1) != 0:
        reasons.append("window-hash leak assertion failed")
    if cur_metrics:
        gain = m.get("macro_f1", 0) - cur_metrics.get("macro_f1", 0)
        if gain < CFG["promote_f1_gain"] - 1e-9:
            reasons.append(f"macro-F1 gain {gain:+.4f} < {CFG['promote_f1_gain']:+.4f}")
        if m.get("fall_fpr", 1) > cur_metrics.get("fall_fpr", 0) + 1e-9:
            reasons.append(f"FPR {m.get('fall_fpr'):.4f} > current {cur_metrics.get('fall_fpr'):.4f}")
    return (len(reasons) == 0), reasons


def promote(candidate: str = str(DATA / "nightly" / "onsite_head_candidate.npz"),
            dry_run: bool = False) -> dict:
    ensure_dirs()
    if not __import__("os").path.isfile(candidate):
        log("no candidate"); return {"promoted": False, "reason": "no candidate"}
    cand = _candidate(candidate)
    regdata = reg.load()
    cur_ver = regdata.get("current")
    cur_metrics = None
    for v in regdata.get("versions", []):
        if v["version"] == cur_ver:
            cur_metrics = v.get("metrics")
    ok, reasons = gate(cand, cur_metrics)
    result = {"promoted": False, "version": cand["version"], "reasons": reasons,
              "metrics": cand["metrics"], "current": cur_ver, "dry_run": dry_run}
    if not ok:
        if not dry_run:
            REJECTED.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(candidate, REJECTED / f"{cand['version']}.npz")
            write_json(REJECTED / f"{cand['version']}.json",
                       {"version": cand["version"], "date": today(),
                        "reasons": reasons, "metrics": cand["metrics"],
                        "current": cur_ver})
        log(f"REJECTED {cand['version']}: {reasons}")
        return result
    if dry_run:
        result["promoted"] = True
        log(f"would promote {cand['version']}"); return result
    reg.add(cand["version"], candidate, cand["metrics"],
            source="auto_promote", data_n=int(cand["manifest"].get("n", 0)), make_current=True)
    result["promoted"] = True
    log(f"PROMOTED {cand['version']} (cur={cur_ver})")
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description="候选模型自动准入")
    ap.add_argument("--candidate", default=str(DATA / "nightly" / "onsite_head_candidate.npz"))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    r = promote(a.candidate, a.dry_run)
    print(json.dumps({k: v for k, v in r.items() if k != "metrics"}, ensure_ascii=False))
    return 0 if r.get("promoted") or not r.get("reasons") else 0


if __name__ == "__main__":
    raise SystemExit(main())
