#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
import_capture.py —— 把 capture_panel 采到的数据导入成训练管线可用的格式

背景（为什么需要这个脚本）：
  capture_panel.py 写出的 CSV **列格式完全兼容**（[frame_id, t, rssi, n_sub, *iq]），
  但有两处与 unified_dataset.py 不匹配，会导致"采了一下午、训练读不到"：
    1) 文件名是 segment_001_walk.csv，而训练端 glob 的是 {sess}_{tag}_*.csv
    2) 标签集是 14 类，训练端 OUR_MAP 只有 8 类

本脚本只做"搬运 + 改名 + 校验"，不做任何数据变换（不重采样、不裁剪、不改列序），
保证导入后的 CSV 与直接采集的完全等价。

用法：
  # 1) 预览（不写文件）
  python import_capture.py --manifest raw/capture/capture_manifest.json --dry-run

  # 2) 正式导入到 raw/
  python import_capture.py --manifest raw/capture/capture_manifest.json

  # 3) 指定输出目录与标签前缀
  python import_capture.py --manifest ... --out-dir raw --prefix P3

产物：
  raw/{prefix}_{label}_{idx:03d}.csv      ← 训练端可直接 glob
  raw/import_capture_report.json          ← 导入清单与校验结果

校验（任一不过则该段跳过并记入报告，绝不静默丢弃）：
  · sidecar/quality 存在且 status != fail
  · demo 段默认排除（demo_excluded_from_training）
  · CSV 列数 = 4 + 2*n_sub（iq 为 imag/real 交错，共 2*n_sub 列）
  · 帧数 >= 20
  · 时间戳单调不减
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path

# ---- 训练端标签空间（unified_dataset.OUR_MAP 的键）----
TRAIN_LABELS = {"empty", "walk", "run", "turn", "jump", "wave", "squat", "fall"}
# ---- capture_panel 新增的 6 类（当前训练端不认识，需先决定映射）----
NEW_LABELS = {"sit", "lie", "stand", "standup", "fastsit", "liedown"}

# 研究层 → 产品层建议映射（只用于报告提示；导入时保持原标签，避免信息丢失）
PRODUCT_SUGGEST = {
    "empty": "empty",
    "walk": "walk",
    "run": "walk",          # 产品层把跑并入"活动"
    "turn": "walk",
    "jump": "activity",
    "wave": "activity",
    "squat": "activity",
    "fall": "fall",
    "sit": "still",
    "lie": "still",
    "stand": "still",
    "standup": "activity",
    "fastsit": "activity",
    "liedown": "activity",
}


def read_csv_shape(path: Path) -> tuple[int, int, bool]:
    """返回 (帧数, 列数, 时间戳是否单调不减)。不加载全部数据，逐行读。"""
    frames = 0
    ncols = -1
    last_t = None
    mono = True
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.reader(f):
            if not row:
                continue
            frames += 1
            if ncols < 0:
                ncols = len(row)
            if last_t is not None:
                try:
                    t = float(row[1])
                    if t < last_t - 1e-9:
                        mono = False
                except (ValueError, IndexError):
                    pass
            try:
                last_t = float(row[1])
            except (ValueError, IndexError):
                pass
    return frames, ncols, mono


def collect_segments(manifest_path: Path) -> list[dict]:
    """从 manifest 里取全部 segment 记录。"""
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data
    for key in ("segments", "items", "records"):
        if isinstance(data.get(key), list):
            return data[key]
    # 有些批次 manifest 是 {batches:[{segments:[...]}]}
    out = []
    for b in data.get("batches", []) or []:
        out.extend(b.get("segments", []) or [])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="导入 capture_panel 采集结果到训练格式")
    ap.add_argument("--manifest", required=True, help="capture_manifest.json 路径")
    ap.add_argument("--out-dir", default="raw", help="输出目录（默认 raw）")
    ap.add_argument("--prefix", default=None, help="文件名前缀（默认用 session 名）")
    ap.add_argument("--include-demo", action="store_true", help="包含 demo 段（默认排除）")
    ap.add_argument("--min-frames", type=int, default=20, help="最少帧数（默认 20）")
    ap.add_argument("--dry-run", action="store_true", help="只校验不写文件")
    ap.add_argument("--report", default="import_capture_report.json")
    args = ap.parse_args()

    manifest = Path(args.manifest)
    if not manifest.exists():
        print(f"[错误] manifest 不存在: {manifest}")
        return 1
    out_dir = Path(args.out_dir)
    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)

    segs = collect_segments(manifest)
    if not segs:
        print(f"[错误] manifest 里没找到 segment 记录: {manifest}")
        return 1

    # 按标签分组编号
    counters: dict[str, int] = {}
    imported, skipped = [], []
    unknown_labels: set[str] = set()

    for seg in segs:
        label = str(seg.get("label", "")).strip()
        src = Path(seg.get("csv_path") or "")
        sid = seg.get("id", src.stem)
        reason = None

        if not label:
            reason = "缺少 label"
        elif not src.exists():
            reason = f"CSV 不存在: {src}"
        elif seg.get("demo_excluded_from_training") and not args.include_demo:
            reason = "demo 段（默认排除）"
        else:
            q = seg.get("quality") or {}
            if str(q.get("status", "")).lower() == "fail":
                reason = f"质量检查未通过: {q.get('reasons')}"
            else:
                frames, ncols, mono = read_csv_shape(src)
                n_sub = int(seg.get("meta", {}).get("n_sub", 64) or 64)
                expect_cols = 4 + 2 * n_sub
                if frames < args.min_frames:
                    reason = f"帧数不足 {frames} < {args.min_frames}"
                elif ncols != expect_cols:
                    reason = f"列数不符 {ncols} != {expect_cols}"
                elif not mono:
                    reason = "时间戳非单调"

        if reason:
            skipped.append({"id": sid, "label": label, "src": str(src), "reason": reason})
            continue

        if label not in TRAIN_LABELS:
            unknown_labels.add(label)

        prefix = args.prefix or str(seg.get("session") or "capture")
        prefix = re.sub(r"[^0-9A-Za-z_\-]", "_", prefix)
        idx = counters.get(label, 0)
        counters[label] = idx + 1
        dst = out_dir / f"{prefix}_{label}_{idx:03d}.csv"

        if not args.dry_run:
            if dst.exists():
                # 绝不覆盖：已有同名文件说明重复导入，直接报错让人工处理
                skipped.append({"id": sid, "label": label, "src": str(src),
                                "reason": f"目标已存在，拒绝覆盖: {dst}"})
                continue
            # 已是唯一真源，直接字节级复制，保证与直接采集完全等价
            dst.write_bytes(src.read_bytes())

        imported.append({"id": sid, "label": label, "dst": str(dst),
                         "frames": frames, "cols": ncols})

    report = {
        "manifest": str(manifest),
        "dry_run": bool(args.dry_run),
        "out_dir": str(out_dir),
        "imported_count": len(imported),
        "skipped_count": len(skipped),
        "per_label": counters,
        "unknown_labels_not_in_training_map": sorted(unknown_labels),
        "product_layer_suggestion": PRODUCT_SUGGEST,
        "imported": imported,
        "skipped": skipped,
    }
    if not args.dry_run:
        (out_dir / args.report).write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[导入] 成功 {len(imported)} 段 / 跳过 {len(skipped)} 段"
          f"{'（dry-run，未写文件）' if args.dry_run else ''}")
    for k, v in sorted(counters.items()):
        flag = "" if k in TRAIN_LABELS else "  ← 训练端尚不认识（需扩 OUR_MAP）"
        print(f"   {k:>9}: {v:>3} 段{flag}")
    if skipped:
        print("\n[跳过明细]")
        for s in skipped[:20]:
            print(f"   {s['id']}: {s['reason']}")
        if len(skipped) > 20:
            print(f"   ... 另有 {len(skipped)-20} 条，见报告")
    if unknown_labels:
        print(f"\n[警告] 以下标签不在当前训练映射里: {sorted(unknown_labels)}")
        print("       → 数据已按原标签导入（不丢信息）；训练前需在 unified_dataset.OUR_MAP 里补映射，")
        print("         或按 PRODUCT_SUGGEST 合并到产品层 5 类（empty / still / walk / activity / fall）。")
    return 0 if imported or args.dry_run else 1


if __name__ == "__main__":
    sys.exit(main())
