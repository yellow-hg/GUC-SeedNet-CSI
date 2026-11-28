# -*- coding: utf-8 -*-
"""audit_report.py —— 每日自检报告（data/daily_report/YYYY-MM-DD.md）。"""
from __future__ import annotations

import argparse
import json

import numpy as np

from common import (DAILY, DATA, ensure_dirs, load_pool, log, read_json, today,
                    write_json)
import model_registry as reg

ALERTS = DATA / "drift_alerts.json"
NIGHT = DATA / "nightly" / "state.json"


def build(day: str | None = None) -> str:
    ensure_dirs()
    day = day or today()
    pool = load_pool(days=1)
    n = int(pool.get("conf", np.zeros(0)).size)
    lines = [f"# 每日自检报告 · {day}", ""]
    if n == 0:
        lines += ["- 当日窗口数：0（无在线样本）", ""]
    else:
        pred = pool["pred"]
        cnt = {int(k): int(v) for k, v in zip(*np.unique(pred, return_counts=True))}
        rej = float(pool["abstain"].mean()) if "abstain" in pool else 0.0
        conf = pool["conf"]
        rooms = {str(k): int(v) for k, v in zip(*np.unique(pool["room"], return_counts=True))}
        versions = {str(k): int(v) for k, v in zip(*np.unique(pool["model_version"], return_counts=True))}
        fall_pred = int((pred == 7).sum())
        lines += [
            f"- 当日窗口数：**{n}**",
            f"- 各房间调用量：{json.dumps(rooms, ensure_ascii=False)}",
            f"- 预测类别分布：{json.dumps(cnt, ensure_ascii=False)}（其中判为跌倒 {fall_pred} 次，含误报，需人工复核）",
            f"- 平均置信：{float(conf.mean()):.4f}；拒识率：{rej:.2%}",
            f"- 模型版本分布：{json.dumps(versions, ensure_ascii=False)}",
        ]
    al = read_json(ALERTS, {}) or {}
    lines.append(f"- 漂移状态：**{'ALERT' if al.get('drift_warning') else 'ok'}**"
                 + (f"；原因：{'; '.join(al.get('reasons', []))}" if al.get("reasons") else ""))
    nst = read_json(NIGHT, {"status": "not_run"}) or {"status": "not_run"}
    lines.append(f"- 夜间任务：{nst.get('status')}（version={nst.get('version')}）")
    r = reg.load()
    lines += [f"- 当前模型：{r.get('current')}", f"- 注册版本数：{len(r.get('versions', []))}", ""]
    lines += ["## 建议", ""]
    if al.get("drift_warning"):
        lines.append("- 触发漂移告警：建议重新做 25 s 空场校准 + 每类 20 段现场微调。")
    if nst.get("status") == "failed":
        lines.append("- 夜间任务失败：检查 `data/nightly/state.json` 的 error，白天服务不受影响。")
    if not al and n == 0:
        lines.append("- 无数据：确认采集进程与在线池写入。")
    out = "\n".join(lines) + "\n"
    p = DAILY / f"{day}.md"
    p.write_text(out, encoding="utf-8")
    log(f"report -> {p}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="每日自检报告")
    ap.add_argument("--day")
    a = ap.parse_args(argv)
    print(build(a.day))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
