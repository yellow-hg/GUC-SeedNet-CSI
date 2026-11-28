# -*- coding: utf-8 -*-
r"""
deploy_calibrate.py —— 守望 · 现场一键部署校准（2026-11-15 新协议）

背景（对照实验 `adapt_compare.py` + `raw/adapt_compare_results.json`，泄漏断言全部 PASS）：
    P1→P2 零样本            7.5~8.1%
    BN 统计适应             9.5~13.9%（几乎无效——旧文档"BN 适应 −8.4"的结论已被本协议取代）
    全量微调 20 段/类       71.0% 准确率 / 跌倒 F1 0.968   ← 当前采用
    K 曲线：K=5 51.7% / K=10 61.9% / K=20 71.0% / K=50 65.8%（K=20 是甜点）
    其它方法：LoRA 43.1%、线性探针 44.5%、类质心 42.0~44.2%（最便宜但更低）

⚠ 口径红线：71.0% / 0.968 是"每类 20 段**现场标注数据** + 全量微调"的校准能力，
   **不是零样本能力**。脚本会在结果与 JSON 里同时写明这一点。

流程（一条命令）：
    1) 空场 25 s 采幅度基线 → 写 raw/amp_baseline.json
    2) 提示按类采集 8 类 × K 段（默认 K=20），带倒计时与段数计数
    3) 按**段**互斥切分适配集/验证集（同段窗口绝不跨集；脚本内含断言）
    4) 全量微调（lr=3e-4、5 epoch、batch=32、focal loss —— 与 adapt_compare.py 的
       FT_LR / ADAPT_EPOCHS / BS 完全一致）
    5) 打印"校准前 vs 校准后"（准确率 / 平衡准确率 / 跌倒 F1）
    6) 导出 raw/seednet_onsite.pth + raw/deploy_calibration.json
       （候选链见 watchman_seed/seed_core.py：seednet_onsite.pth 存在时自动置首）

用法：
    :: 真实一键校准（RX 板接 COM12）
    F:\newwork\.venv-gpu\Scripts\python.exe F:\newwork\csi_firmware\tools\deploy_calibrate.py --port COM12

    :: 离线演练：用已有 CSV 目录当"现场数据"（不需要板子，用于验证流程/训练能否跑通）
    F:\newwork\.venv-gpu\Scripts\python.exe F:\newwork\csi_firmware\tools\deploy_calibrate.py ^
        --from-csv F:\newwork\csi_firmware\tools\raw --session p2 ^
        --out-model F:\newwork\csi_firmware\tools\raw\seednet_onsite_trial.pth ^
        --out-json F:\newwork\csi_firmware\tools\raw\deploy_calibration_trial.json

    :: 只测切分/断言逻辑（无硬件、无训练）
    F:\newwork\.venv-gpu\Scripts\python.exe F:\newwork\csi_firmware\tools\deploy_calibrate.py --self-test

    :: 查看参数
    F:\newwork\.venv-gpu\Scripts\python.exe F:\newwork\csi_firmware\tools\deploy_calibrate.py --help
"""
import os
import sys
import json
import csv
import time
import argparse
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np

import config
from csi_io import load_csi_csv
from unified_dataset import (OUR_MAP, U2I, to_windows, pad_subcarriers,
                             DS_OUR, N_SUB, WIN)

# ---- 与 adapt_compare.py 完全一致的固定超参（不要在此处另立数值）----
import adapt_compare as AC
import clean_protocol as CP
from cnn_model import CSICNN

FT_LR = AC.FT_LR                 # 3e-4
ADAPT_EPOCHS = AC.ADAPT_EPOCHS   # 5
BS = AC.BS                       # 32

CLASS_ORDER = ["empty", "walk", "run", "turn", "jump", "wave", "squat", "fall"]
CN = {"empty": "无人", "walk": "行走", "run": "跑步", "turn": "转身",
      "jump": "跳跃", "wave": "挥手", "squat": "蹲下", "fall": "跌倒"}

# 离线对照结论（adapt_compare_results.json / tab_adapt_compare.md）
REFERENCE = {
    "protocol": "P1→P2 跨位置，按段互斥；20 段/类适配 + 其余段独立测试；3 seeds",
    "k_curve_acc": {"5": 0.517, "10": 0.619, "20": 0.710, "50": 0.658},
    "k20_acc": 0.710,
    "k20_bal": 0.619,
    "k20_fall_f1": 0.968,
    "zero_shot_acc_range": [0.075, 0.081],
    "bn_adapt_acc_range": [0.095, 0.139],
    "note": "以上为离线协议结果；本脚本是“现场标注数据 + 微调”的部署流程，"
            "不是零样本能力。现场留出验证集通常小于离线测试集，数字会有波动。",
}

MIN_K = 10  # 不足 10 段/类无法校准


# ============================================================
# 数据
# ============================================================
def build_dataset_from_files(pairs):
    """pairs: [(class_tag, csv_path), ...] -> X[n,200,64], y[n], seg[n], 统计"""
    X, y, seg, per_class = [], [], [], {}
    seg_id = 0
    for tag, path in pairs:
        uni = OUR_MAP.get(tag)
        if uni is None:
            continue
        try:
            ts, rssi, amp, ph = load_csi_csv(path)
        except Exception as e:
            print(f"  [跳过] {os.path.basename(path)}: {e}")
            continue
        w = to_windows(amp, DS_OUR)
        if w is None:
            print(f"  [跳过] {os.path.basename(path)}: 帧数不足一个窗口")
            continue
        w = pad_subcarriers(w)
        X.append(w)
        y.extend([U2I[uni]] * len(w))
        seg.extend([seg_id] * len(w))
        per_class.setdefault(tag, []).append(os.path.basename(path))
        seg_id += 1
    if not X:
        raise SystemExit("[错误] 没有可用数据：请检查 CSV 命名是否为 {session}_{class}_{idx:03d}.csv")
    X = np.concatenate(X).astype(np.float32)
    y = np.array(y, np.int64)
    seg = np.array(seg, np.int64)
    return X, y, seg, per_class


def load_from_csv_dir(csv_dir, session, k):
    """从已有 CSV 目录取每类前 k 段（离线演练/自测用）。"""
    import glob
    pairs = []
    for tag in CLASS_ORDER:
        files = sorted(glob.glob(os.path.join(csv_dir, f"{session}_{tag}_*.csv")))
        if not files:
            continue
        for f in files[:k]:
            pairs.append((tag, f))
    if not pairs:
        raise SystemExit(f"[错误] 目录 {csv_dir} 下没有 {session}_<class>_*.csv")
    return pairs


# ============================================================
# 切分（核心：按段互斥 + 断言）
# ============================================================
def split_adapt_val(y, seg, k_requested, seed=0, val_ratio=0.2):
    """每类取 k 段预算，其中 80% 适配、20% 验证；同段窗口不跨集。

    - k_use = min(k_requested, 该类可用段数)；若 < k_requested 记为降级
    - 每类至少留 val_ratio 段做验证；k_use<10 时由调用方拒绝
    - 返回 a_idx, v_idx, meta；内部含段级/窗口级互斥断言
    """
    rng = np.random.default_rng(seed)
    a_segs, v_segs, per_class = set(), set(), {}
    for c in sorted(set(y.tolist())):
        s_all = np.unique(seg[y == c])
        if len(s_all) < MIN_K:
            raise SystemExit(
                f"[错误] 类 {c} 只有 {len(s_all)} 段（< {MIN_K}），无法校准；"
                f"请补采该类到至少 {MIN_K} 段。")
        k_use = min(k_requested, len(s_all))
        n_val = max(2, int(round(k_use * val_ratio)))
        n_val = min(n_val, k_use - 2)      # 至少留 2 段适配
        s_shuf = s_all.copy()
        rng.shuffle(s_shuf)
        budget = [int(s) for s in s_shuf[:k_use]]   # 严格按 K 段预算（不会偷用多余段）
        v_segs.update(budget[:n_val])
        a_segs.update(budget[n_val:])
        per_class[int(c)] = dict(
            class_tag=[t for t, u in OUR_MAP.items() if U2I[u] == c][0],
            available_segments=int(len(s_all)), k_use=int(k_use),
            adapt=int(k_use - n_val), val=int(n_val),
            degraded=bool(k_use < k_requested))
    # —— 泄漏断言（段级）——
    assert a_segs.isdisjoint(v_segs), "适配段与验证段重叠！"
    a_idx = np.array([i for i in range(len(y)) if int(seg[i]) in a_segs], np.int64)
    v_idx = np.array([i for i in range(len(y)) if int(seg[i]) in v_segs], np.int64)
    # —— 泄漏断言（窗口级）——
    a_win = set(int(s) for s in seg[a_idx])
    v_win = set(int(s) for s in seg[v_idx])
    assert a_win.isdisjoint(v_win), "适配窗与验证窗所属段重叠！"
    assert len(a_idx) + len(v_idx) <= len(y), "分配窗口数超过总窗口数！"
    unassigned = int(len(y) - len(a_idx) - len(v_idx))   # 仅当每类可用段数 > K 时出现
    meta = dict(k_requested=int(k_requested),
                adapt_segments=len(a_segs), val_segments=len(v_segs),
                adapt_windows=int(len(a_idx)), val_windows=int(len(v_idx)),
                unassigned_windows=unassigned,
                per_class=per_class,
                degraded_classes=[t for t, d in per_class.items() if d["degraded"]],
                adapt_val_segment_overlap=0, adapt_val_window_overlap=0,
                assertion_segment_disjoint=True, assertion_window_disjoint=True,
                assertion_all_budget_windows_assigned=(unassigned == 0))
    return a_idx, v_idx, meta


def check_k_support(y, seg, k_requested):
    """采集前/加载后检查：哪些类不足 k、哪些类不足 10。"""
    info = {}
    for c in sorted(set(y.tolist())):
        n = int(len(np.unique(seg[y == c])))
        info[int(c)] = n
    short = {c: n for c, n in info.items() if n < k_requested}
    fatal = {c: n for c, n in info.items() if n < MIN_K}
    return info, short, fatal


# ============================================================
# 模型
# ============================================================
def load_base(path, dev):
    """加载基座模型。返回 (net, ckpt_meta)。"""
    import torch
    from seednet_model import SeedNet
    from riseednet_model import RuSeedNet
    if not os.path.exists(path):
        raise SystemExit(f"[错误] 基座模型不存在: {path}")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    st = ck.get("state", ck)
    arch = ck.get("arch", "cnn")
    key = next((k for k in st if k.endswith("domain_head.3.weight")), None)
    n_domain = int(st[key].shape[0]) if key is not None else 12
    base = dict(n_sub=int(ck.get("n_sub", N_SUB)),
                window=int(ck.get("win", WIN)), n_class=9)
    if arch == "seednet":
        net = SeedNet(n_coarse=3, n_domain=n_domain, **base)
    elif arch == "riseednet":
        net = RuSeedNet(n_coarse=3, n_domain=n_domain, **base)
    else:
        net = CSICNN(n_coarse=3, n_domain=n_domain, use_domain_head=False,
                     use_recon=True, **base)
    missing, unexpected = net.load_state_dict(st, strict=False)
    if missing or unexpected:
        print(f"  [模型] load_state_dict strict=False: missing={len(missing)} unexpected={len(unexpected)}")
    net.to(dev).eval()
    meta = dict(path=path, arch=arch, n_domain=n_domain,
                temperature=float(ck.get("temperature", 1.0)),
                tau=(float(ck["tau"]) if ck.get("tau") is not None else None),
                centroids=(ck["centroids"] if ck.get("centroids") is not None else None))
    return net, meta


def save_onsite(net, meta, out_model, deploy_info):
    """导出可被 seed_core.Watchman 直接加载的 onsite 模型。"""
    import torch
    payload = {
        "state": net.state_dict(),
        "arch": meta.get("arch", "cnn"),
        "n_sub": N_SUB, "win": WIN,
        "temperature": meta.get("temperature", 1.0),
        "deploy_calibration": deploy_info,
        "ts": datetime.now().isoformat(timespec="seconds"),
    }
    if meta.get("tau") is not None:
        payload["tau"] = meta["tau"]
    if meta.get("centroids") is not None:
        payload["centroids"] = meta["centroids"]
    tmp = out_model + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, out_model)
    return out_model


# ============================================================
# 采集（真实板子）
# ============================================================
def capture_baseline(ser, seconds, out_json):
    import collect as COL
    print(f"\n[1/3] 空场基线：请全员离开房间，采集 {seconds} s ...")
    for s in (3, 2, 1):
        print(f"    {s} ...", end="\r", flush=True)
        time.sleep(1)
    rows, m = COL.record_segment(ser, seconds)
    if not rows:
        raise SystemExit("[错误] 空场基线 0 帧：检查 TX 是否在发、RX 串口是否为 COM12、AP 是否连上。")
    amps = []
    for r in rows:
        iq = np.asarray(r[4:], dtype=np.float64)
        imag, real = iq[0::2], iq[1::2]
        amps.append(np.sqrt(real ** 2 + imag ** 2))
    A = np.stack(amps)
    info = {
        "amp_mean": float(A.mean()), "amp_std": float(A.std()),
        "fps": float(m.get("fs", 0.0)), "n_frames": int(len(rows)),
        "ts": datetime.now().isoformat(timespec="seconds"),
        "note": f"deploy_calibrate 空场 {seconds}s；有效子载波 {config.N_SUB_EFFECTIVE}/{config.N_SUB_NOMINAL}",
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    print(f"  → 基线 amp_mean={info['amp_mean']:.3f}  fps={info['fps']:.1f}  frames={info['n_frames']}")
    print(f"  → 已写 {out_json}")
    return info


def capture_classes(ser, session, out_dir, k, seconds):
    import collect as COL
    os.makedirs(out_dir, exist_ok=True)
    pairs = []
    total = len(CLASS_ORDER) * k
    done = 0
    print(f"\n[2/3] 现场采集：{len(CLASS_ORDER)} 类 × {k} 段 = {total} 段，每段 {seconds} s")
    print("      提示：无人段需空房间；跌倒段只在软垫/床垫模拟，严禁硬地跌倒。")
    for tag in CLASS_ORDER:
        print(f"\n  ── {CN[tag]}（{tag}）× {k} 段 ──")
        for i in range(1, k + 1):
            tips = {"empty": "房间保持无人", "fall": "在软垫上模拟跌倒",
                    "squat": "从站立到蹲下", "jump": "原地跳跃"}.get(tag, f"做 {CN[tag]} 动作")
            COL.countdown(3, f"{CN[tag]} 第 {i}/{k} 段（{tips}）")
            rows, m = COL.record_segment(ser, seconds)
            if not rows:
                raise SystemExit(f"[错误] {tag} 第 {i} 段 0 帧：检查串口/AP/供电。")
            name = f"{session}_{tag}_{i:03d}.csv"
            path = os.path.join(out_dir, name)
            with open(path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerows(rows)
            pairs.append((tag, path))
            done += 1
            print(f"    ✓ {name}  {m.get('frames', 0)} 帧  {m.get('fs', 0):.1f} Hz"
                  f"  [{done}/{total}]")
    return pairs


# ============================================================
# 主流程
# ============================================================
def run(args):
    import torch
    dev = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    t_start = time.time()

    # ---------- 采集 ----------
    session = args.session
    if args.from_csv:
        pairs = load_from_csv_dir(args.from_csv, session, args.k)
        baseline = None
        mode = "dry_run" if args.dry_run else "from_csv"
        print(f"[1/3] {'dry-run：' if args.dry_run else '离线模式：'}跳过空场基线"
              f"（使用已有 CSV 目录 {args.from_csv}）")
    else:
        import serial
        mode = "serial"
        print(f"[1/3] 打开串口 {args.port} @ {args.baud} ...")
        try:
            ser = serial.Serial(args.port, args.baud, timeout=0.2)
        except Exception as e:
            raise SystemExit(f"[错误] 打不开串口 {args.port}: {e}\n"
                             f"       检查：RX 板是否接 COM12、CH343 驱动、是否被其它进程占用。")
        try:
            baseline = capture_baseline(ser, args.baseline_seconds, args.baseline_json)
            if baseline:
                import shutil
                shutil.copyfile(args.baseline_json, config.AMP_BASELINE_JSON)
                print(f"  → 已同步产品基线 {config.AMP_BASELINE_JSON}")
            pairs = capture_classes(ser, session, args.out_dir, args.k, args.seconds)
        finally:
            try:
                ser.close()
            except Exception:
                pass
    if not args.from_csv:
        print(f"\n[采集完成] 共 {len(pairs)} 段，文件在 {args.out_dir}")

    # ---------- 建数据集 ----------
    X, y, seg, per_class = build_dataset_from_files(pairs)
    print(f"\n[数据] 窗口 {X.shape[0]} 个 / 段 {len(np.unique(seg))} 个 / 类别 {len(np.unique(y))} 类")
    info, short, fatal = check_k_support(y, seg, args.k)
    if fatal:
        raise SystemExit(f"[错误] 以下类不足 {MIN_K} 段，无法校准：{fatal}")
    degrade = {}
    if short:
        degrade = short
        print(f"  ⚠ 以下类不足 {args.k} 段，按可用段数降级：{short}")

    # ---------- 切分 ----------
    a_idx, v_idx, split_meta = split_adapt_val(y, seg, args.k, seed=args.seed)
    print(f"\n[切分] 适配 {split_meta['adapt_segments']} 段/{split_meta['adapt_windows']} 窗  |  "
          f"验证 {split_meta['val_segments']} 段/{split_meta['val_windows']} 窗  "
          f"（段互斥断言 PASS，窗口互斥断言 PASS）")

    # ---------- 基座 + 校准前 ----------
    base_path = args.base or (os.path.join(config.RAW, "base_p1_only.pth")
                              if os.path.exists(os.path.join(config.RAW, "base_p1_only.pth"))
                              else config.model_path())
    print(f"\n[基座] {base_path}")
    net, base_meta = load_base(base_path, dev)
    before, _ = CP.evaluate(net, X, y, v_idx, dev)
    print(f"[校准前] 验证集: acc={before['acc']:.1%}  bal={before['bal']:.1%}  "
          f"macro-F1={before['f1']:.3f}  fall-F1={before['fall_f1']:.3f}  (n={before['n']})")

    # ---------- 全量微调 ----------
    print(f"\n[3/3] 全量微调：lr={FT_LR:g}  epochs={ADAPT_EPOCHS}  batch={BS}  "
          f"适配窗={len(a_idx)}  （与 adapt_compare.py 固定值一致）")
    t0 = time.time()
    net2 = AC.finetune(net, X, y, a_idx, dev, epochs=ADAPT_EPOCHS, lr=FT_LR, seed=args.seed)
    ft_seconds = time.time() - t0
    after, _ = CP.evaluate(net2, X, y, v_idx, dev)
    print(f"[校准后] 验证集: acc={after['acc']:.1%}  bal={after['bal']:.1%}  "
          f"macro-F1={after['f1']:.3f}  fall-F1={after['fall_f1']:.3f}  (n={after['n']}，微调 {ft_seconds:.0f}s)")

    print("\n" + "=" * 68)
    print(f"{'指标':<14}{'校准前':>12}{'校准后':>12}{'变化':>12}")
    print("-" * 68)
    for key, label in (("acc", "准确率"), ("bal", "平衡准确率"),
                       ("f1", "macro-F1"), ("fall_f1", "跌倒 F1")):
        d = after[key] - before[key]
        print(f"{label:<14}{before[key]:>12.4f}{after[key]:>12.4f}{d:>+12.4f}")
    print("=" * 68)
    print("⚠ 口径：本结果是**同一次现场采集内的留出验证**（段级互斥），"
          "不是跨位置/跨人的泛化证明。")
    print("⚠ 参考：离线对照协议（P1→P2，20 段/类适配 + 独立测试）acc=71.0%、跌倒 F1=0.968；"
          "零样本仅 7.5~8.1%——本流程依赖现场标注数据，不是零样本能力。")
    print(f"⚠ K 曲线：K=5 {REFERENCE['k_curve_acc']['5']:.1%} / K=10 {REFERENCE['k_curve_acc']['10']:.1%}"
          f" / K=20 {REFERENCE['k_curve_acc']['20']:.1%} / K=50 {REFERENCE['k_curve_acc']['50']:.1%}（K=20 甜点）。")

    # ---------- 导出 ----------
    deploy_info = dict(
        time=datetime.now().isoformat(timespec="seconds"),
        session=session, mode=mode, device=str(dev), dry_run=bool(args.dry_run),
        k_requested=args.k, seconds_per_segment=args.seconds,
        classes=CLASS_ORDER, class_counts={CN[t]: len(per_class.get(t, [])) for t in CLASS_ORDER},
        degrade=degrade, split=split_meta,
        base_model=base_meta,
        before=before, after=after,
        delta={k: float(after[k] - before[k]) for k in ("acc", "bal", "f1", "fall_f1")},
        protocol=dict(ft_lr=FT_LR, epochs=ADAPT_EPOCHS, batch=BS,
                      optimizer="AdamW(wd=1e-2)", loss="focal(gamma=2)+class-alpha"),
        baseline=baseline,
        reference=REFERENCE,
        assertions=dict(adapt_val_segment_disjoint=split_meta["assertion_segment_disjoint"],
                        adapt_val_window_disjoint=split_meta["assertion_window_disjoint"],
                        all_budget_windows_assigned=split_meta["assertion_all_budget_windows_assigned"],
                        unassigned_windows=split_meta["unassigned_windows"]),
        elapsed_s=round(time.time() - t_start, 1),
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(deploy_info, f, ensure_ascii=False, indent=2)
    print(f"\n[导出] 校准记录 → {args.out_json}")
    if args.no_export:
        print("[导出] --no-export 已开启，不写模型文件")
    else:
        save_onsite(net2, base_meta, args.out_model, deploy_info)
        print(f"[导出] 校准模型 → {args.out_model}")
        print("       候选链：seednet_onsite.pth 存在时，seed_core 会自动优先加载它。")
    print(f"\n[完成] 总耗时 {time.time() - t_start:.0f}s")
    return 0


# ============================================================
# 自检（无硬件 / 无训练）
# ============================================================
def self_test():
    print("=" * 68)
    print("deploy_calibrate 自检：切分 / 降级 / 泄漏断言")
    print("=" * 68)
    ok = True

    def synth(n_class=8, n_seg=20, n_win=5):
        y, seg, sid = [], [], 0
        for c in range(n_class):
            for _ in range(n_seg):
                y.extend([c] * n_win)
                seg.extend([sid] * n_win)
                sid += 1
        return np.array(y), np.array(seg)

    for k, exp_adapt in ((20, 16), (10, 8), (5, 3)):
        # 每类至少 10 段（MIN_K）才可调用；K=5 用 10 段预算验证"少于 K 不崩"
        y, seg = synth(n_seg=max(k, MIN_K))
        a, v, m = split_adapt_val(y, seg, k, seed=0)
        a_segs = set(int(s) for s in seg[a])
        v_segs = set(int(s) for s in seg[v])
        cond = (a_segs.isdisjoint(v_segs) and len(a) + len(v) <= len(y)
                and m["per_class"][0]["adapt"] == exp_adapt)
        print(f"  [{'PASS' if cond else 'FAIL'}] K={k}: adapt={m['adapt_segments']}段/{len(a)}窗, "
              f"val={m['val_segments']}段/{len(v)}窗, 互斥={a_segs.isdisjoint(v_segs)}, "
              f"未用窗={m['unassigned_windows']}")
        ok &= cond

    # 降级：某类只有 12 段
    y, seg = synth(n_class=8, n_seg=20)
    # 删掉 class 0 的 8 个段
    keep = ~np.isin(seg, np.unique(seg[y == 0])[:8])
    y2, seg2 = y[keep], seg[keep]
    a, v, m = split_adapt_val(y2, seg2, 20, seed=0)
    d = m["per_class"][0]
    cond = (d["k_use"] == 12 and d["degraded"] and d["adapt"] + d["val"] == 12)
    print(f"  [{'PASS' if cond else 'FAIL'}] 降级：class0 available={d['available_segments']} "
          f"k_use={d['k_use']} adapt={d['adapt']} val={d['val']}")
    ok &= cond

    # 不足 10 段 → 必须拒绝
    keep = ~np.isin(seg, np.unique(seg[y == 1])[:13])
    y3, seg3 = y[keep], seg[keep]
    try:
        split_adapt_val(y3, seg3, 20, seed=0)
        print("  [FAIL] 不足 10 段未拒绝")
        ok = False
    except SystemExit as e:
        print(f"  [PASS] 不足 10 段被拒绝：{str(e)[:60]}...")

    print("\n自检结果:", "全部 PASS" if ok else "存在 FAIL")
    print("⚠ 自检只验证切分/断言逻辑；真实校准需要板子与现场标注数据。")
    return 0 if ok else 1


# ============================================================
def main():
    ap = argparse.ArgumentParser(
        description="守望 · 现场一键部署校准（空场 25s → 每类 20 段 → 全量微调）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--port", default=config.PORT_RX, help="RX 串口（默认 COM12）")
    ap.add_argument("--baud", type=int, default=config.BAUD)
    ap.add_argument("--k", type=int, default=20, help="每类采集段数（K=20 为实验甜点；不足可降到 10）")
    ap.add_argument("--seconds", type=float, default=10.0, help="每段采集秒数")
    ap.add_argument("--baseline-seconds", type=float, default=25.0, help="空场基线秒数")
    ap.add_argument("--baseline-json", default=None,
                    help="空场基线输出路径（默认 raw/amp_baseline_onsite.json）")
    ap.add_argument("--session", default=None, help="场次名（默认 onsite_YYYYmmdd_HHMM）")
    ap.add_argument("--out-dir", default=None, help="现场 CSV 输出目录（默认 raw/onsite/<session>）")
    ap.add_argument("--from-csv", default=None,
                    help="离线模式：从该目录读 {session}_{class}_*.csv（跳过采集与基线）")
    ap.add_argument("--dry-run", action="store_true",
                    help="用现有 P2 数据模拟现场（无板子）；不覆盖产品模型与产品基线")
    ap.add_argument("--base", default=None, help="基座 .pth（默认 raw/base_p1_only.pth，缺失则候选链）")
    ap.add_argument("--out-model", default=None, help="默认 raw/seednet_onsite.pth")
    ap.add_argument("--out-json", default=None, help="默认 raw/deploy_calibration.json")
    ap.add_argument("--device", default="auto", help="auto / cuda / cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-export", action="store_true", help="只评估，不写模型/JSON")
    ap.add_argument("--self-test", action="store_true", help="只跑切分与断言自检")
    args = ap.parse_args()

    if args.self_test:
        return self_test()
    if args.dry_run:
        if args.from_csv is None:
            args.from_csv = config.RAW
        if args.session is None:
            args.session = "p2"
        if args.out_model is None:
            args.out_model = os.path.join(config.RAW, "seednet_onsite.dryrun.pth")
        if args.out_json is None:
            args.out_json = os.path.join(config.RAW, "deploy_calibration.dryrun.json")
        if args.baseline_json is None:
            args.baseline_json = os.path.join(config.RAW, "amp_baseline_onsite.dryrun.json")
        print("[dry-run] 用 P2 数据模拟现场：不读写产品基线，不覆盖 raw/seednet_onsite.pth")
    else:
        if args.session is None:
            args.session = "onsite_" + datetime.now().strftime("%Y%m%d_%H%M")
        if args.out_model is None:
            args.out_model = os.path.join(config.RAW, "seednet_onsite.pth")
        if args.out_json is None:
            args.out_json = os.path.join(config.RAW, "deploy_calibration.json")
        if args.baseline_json is None:
            args.baseline_json = os.path.join(config.RAW, "amp_baseline_onsite.json")
    if args.out_dir is None:
        args.out_dir = os.path.join(config.RAW, "onsite", args.session)
    if args.k < MIN_K:
        ap.error(f"--k 不能小于 {MIN_K}（不足 {MIN_K} 段/类无法校准）")
    return run(args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n\n[中断] Ctrl+C：已停止，未写入任何模型/JSON。"
              "（已采集的 CSV 保留在输出目录，可复跑或改用 --from-csv）")
        sys.exit(130)
