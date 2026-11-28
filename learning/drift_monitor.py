# -*- coding: utf-8 -*-
"""drift_monitor.py —— 每日漂移检测。

指标：嵌入均值的马氏距离（对角协方差）、平均置信、拒识率、各房间调用量。
触发（任一）：马氏距离 > 训练期 p99（或兜底阈值）、置信均值下降 >15%、拒识率 >40%。
产出：data/drift_alerts.json；供 /health 读取 drift_warning。
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from common import (CFG, DATA, POOL, ensure_dirs, load_npz, load_pool, log,
                    pool_files, read_json, today, write_json)

BASELINE = DATA / "baseline.json"
ALERTS = DATA / "drift_alerts.json"


def fit_baseline(emb: np.ndarray, conf: np.ndarray | None = None, p99: float | None = None):
    ensure_dirs()
    mu = emb.mean(0).astype(np.float64)
    var = emb.var(0).astype(np.float64) + 1e-6
    if p99 is None:
        # 用训练嵌入到中心的距离分布估 p99（逐样本）
        d = np.sqrt((((emb - mu) ** 2) / var).sum(1))
        p99 = float(np.percentile(d, 99)) if d.size else CFG["drift_maha_sigmas"]
    obj = {
        "mean": mu.tolist(), "var": var.tolist(), "p99": p99,
        "conf_mean": float(conf.mean()) if conf is not None and conf.size else None,
        "n": int(emb.shape[0]), "updated": today(),
    }
    write_json(BASELINE, obj)
    log(f"baseline updated: n={obj['n']} p99={p99:.3f}")
    return obj


def maha(mean_vec, base) -> float:
    mu = np.asarray(base["mean"], np.float64)
    var = np.asarray(base["var"], np.float64)
    return float(np.sqrt((((mean_vec - mu) ** 2) / var).sum()))


def daily_check(day: str | None = None) -> dict:
    ensure_dirs()
    base = read_json(BASELINE)
    pool = load_pool(days=1)
    if not pool or "emb" not in pool:
        log("no data today")
        return {"day": today(), "status": "no_data", "drift_warning": False}
    emb = pool["emb"].astype(np.float64)
    conf = pool["conf"]
    rej = float(pool["abstain"].mean()) if "abstain" in pool else 0.0
    rooms = {str(k): int(v) for k, v in zip(*np.unique(pool["room"], return_counts=True))}
    reasons = []
    m = None
    if base:
        m = maha(emb.mean(0), base)
        if m > base.get("p99", CFG["drift_maha_sigmas"]):
            reasons.append(f"mahalanobis {m:.2f} > p99 {base['p99']:.2f}")
        if base.get("conf_mean") and conf.mean() < base["conf_mean"] * (1 - CFG["drift_conf_drop"]):
            reasons.append(f"conf_mean {conf.mean():.3f} < {base['conf_mean']:.3f}×0.85")
    else:
        reasons.append("no baseline fitted; run --set-baseline first (warning only)")
    if rej > CFG["drift_reject_rate"]:
        reasons.append(f"reject_rate {rej:.2f} > {CFG['drift_reject_rate']}")
    warn = bool(reasons) and not (len(reasons) == 1 and reasons[0].startswith("no baseline"))
    rec = {
        "day": day or today(), "status": "alert" if warn else "ok",
        "drift_warning": warn, "mahalanobis": m,
        "p99": base.get("p99") if base else None,
        "conf_mean": float(conf.mean()), "reject_rate": rej,
        "rooms": rooms, "windows": int(emb.shape[0]),
        "reasons": reasons, "checked_at": today(),
        "baseline_updated": base.get("updated") if base else None,
    }
    hist = read_json(ALERTS, {"history": []}) or {"history": []}
    hist["history"] = (hist.get("history") or [])[-29:] + [rec]
    hist.update({k: v for k, v in rec.items() if k != "rooms"})
    write_json(ALERTS, hist)
    log(json.dumps({k: rec[k] for k in ("day", "status", "drift_warning", "reasons")}, ensure_ascii=False))
    return rec


def health_flag() -> bool:
    return bool((read_json(ALERTS, {}) or {}).get("drift_warning", False))


def main(argv=None):
    ap = argparse.ArgumentParser(description="每日漂移检测")
    ap.add_argument("--set-baseline", dest="base_npz", help="训练嵌入 npz，键 emb / conf")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--print-warning", action="store_true")
    a = ap.parse_args(argv)
    if a.base_npz:
        d = load_npz(__import__("pathlib").Path(a.base_npz))
        fit_baseline(d["emb"], d.get("conf"))
        return 0
    if a.print_warning:
        print("true" if health_flag() else "false")
        return 0
    daily_check()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
