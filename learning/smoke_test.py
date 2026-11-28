# -*- coding: utf-8 -*-
"""smoke_test.py —— 端到端冒烟测试（合成数据，隔离目录，不在生产数据里留痕）。

运行：python smoke_test.py
覆盖：采集→去重→漂移→自动标注→夜间重训（含泄漏断言）→自动准入→注册/回滚→自检报告。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PY = sys.executable


def run(args, env):
    r = subprocess.run([PY, *args], cwd=HERE, env=env, capture_output=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        print(r.stdout); print(r.stderr)
        raise SystemExit(f"FAILED: {' '.join(args)}")
    return r.stdout


def main():
    tmp = Path(tempfile.mkdtemp(prefix="learn_smoke_"))
    env = dict(os.environ, LEARNING_DATA=str(tmp), PYTHONIOENCODING="utf-8")
    rng = np.random.RandomState(0)
    n_seg, per_seg, n_classes = 60, 8, 9
    segs = np.array([f"s{i}" for i in range(n_seg)])
    labels = np.tile(np.arange(n_classes), per_seg * n_seg // n_classes + 1)[: n_seg * per_seg]
    seg_ids = np.repeat(segs, per_seg)
    centers = rng.randn(n_classes, 128) * 2.0
    emb = centers[labels] + rng.randn(labels.size, 128) * 0.8
    base = tmp / "base_train.npz"
    np.savez_compressed(base, emb=emb.astype(np.float32), label=labels.astype(np.int64),
                        seg_id=seg_ids.astype(str))

    # 注册当前稳定版 v0（占位文件）
    dummy = tmp / "v0.npz"; np.savez_compressed(dummy, x=np.zeros(1))
    run(["model_registry.py", "--add", "v0", str(dummy)], env)

    # 在线池：300 条，混合高/低置信
    records = []
    for i in range(300):
        k = i % n_classes
        e = centers[k] + rng.randn(128) * 0.8
        conf = float(rng.choice([0.97, 0.98, 0.42, 0.30, 0.70], p=[.3, .3, .15, .15, .1]))
        records.append({"embedding": e.round(4).tolist(), "pred": k, "conf": conf,
                        "seg_id": f"s{i % n_seg}", "room": "P1",
                        "model_version": "v0", "votes": 3 if conf > 0.9 else 1,
                        "abstain": conf < 0.35})
    jl = tmp / "in.jsonl"
    jl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records), encoding="utf-8")
    out = run(["collect_samples.py", "--input", str(jl)], env)
    print(out.strip().splitlines()[-1])
    run(["collect_samples.py", "--stats"], env)

    # 漂移：先建基线（用训练嵌入），再检测
    run(["drift_monitor.py", "--set-baseline", str(base)], env)
    run(["drift_monitor.py", "--check"], env)

    # 自动标注
    run(["auto_label.py", "--run"], env)

    # 夜间重训（含段分组 + 哈希互斥断言）
    run(["nightly_retrain.py", "--base-npz", str(base)], env)

    # 自动准入（首次无现行指标 → 应通过）
    out = run(["auto_promote.py"], env)
    assert '"promoted": true' in out.replace(" ", "") or "PROMOTED" in out, out

    # 回滚：再注册一个 v9 并回滚
    run(["model_registry.py", "--add", "v9", str(dummy)], env)
    run(["model_registry.py", "--rollback", "1"], env)

    # 每日报告
    rep = run(["audit_report.py"], env)
    assert "当日窗口数" in rep

    print("SMOKE PASS")
    print("artifacts:", tmp)


if __name__ == "__main__":
    main()
