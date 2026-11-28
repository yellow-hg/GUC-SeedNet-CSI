#!/usr/bin/env python3
"""论文核心实验：固定测试集的校准恢复曲线 + 跨房间零样本/校准

产出两篇论文所需的全部数字：

实验 E-A（论文 A 核心）
  在 P1+P2 内部固定同一留出集，比较 K = 0/5/10/20/50 的少样本校准准确率。
  修复此前"不同 K 使用不同测试集"的缺陷。

实验 E-B（论文 A 核心）
  仅用 P1+P2 训练线性头，在 P03（新房间、新采集 66 段）上做零样本测试；
  再用 K 段 P03 标注适配，测试剩余 P03 段——给出跨房间恢复曲线。

协议约束（写进论文的方法节）
  - 以"段"为最小单位，同一段的所有窗口只出现在一个集合中
  - 校准用的 K 段从训练侧抽取，测试侧完全不参与任何拟合
  - 特征固定为预训练骨干的 128 维嵌入（冻结），只拟合线性头
  - 每个 K 重复 5 次随机抽取，报告均值±标准差

输出：raw/paper_experiments.json
"""
from __future__ import annotations
import glob
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, r"F:\newwork\csi_firmware\tools")
sys.path.insert(0, r"F:\newwork\watchman_seed")

from csi_io import load_csi_csv  # noqa: E402
from seed_core import Watchman  # noqa: E402
import unified_dataset as U  # noqa: E402

RAW = Path(r"F:\newwork\csi_firmware\tools\raw")
CACHE = RAW / "_paper_emb_cache.npz"
WIN, STRIDE = 200, 100
KS = [0, 5, 10, 20, 50]
REPEATS = 5
SEED = 0

# P03 四类 → 九类口径
P03_MAP = {"empty": "无人", "walk": "行走", "run": "跑步", "sit": "坐着", "stand": "坐着"}


def win_amp(amp):
    a = amp[::2]
    out = []
    for i in range(0, max(1, len(a) - WIN), STRIDE):
        w = a[i:i + WIN]
        if len(w) == WIN:
            out.append(w)
    return out


def collect_segments():
    """返回 [{split, label, file}]，按段组织。"""
    items = []
    # P1 / P2 旧数据（八类）
    for pos in ("p1", "p2"):
        for f in sorted(glob.glob(str(RAW / f"{pos}_*.csv"))):
            base = os.path.basename(f)
            parts = base.split("_")
            if len(parts) < 3:
                continue
            tag = parts[1]
            if tag not in U.OUR_MAP:
                continue
            _en = U.OUR_MAP[tag]
            # 统一为中文标签，与 P03 对齐
            _cn = U.UNIFIED_CN[U.UNIFIED.index(_en)] if _en in U.UNIFIED else _en
            items.append(dict(split=pos.upper(), label=_cn, file=f))
    # P03 新采集
    for f in sorted(glob.glob(str(RAW / "capture" / "**" / "segment_*.csv"), recursive=True)):
        tag = os.path.basename(f).rsplit("_", 1)[-1].replace(".csv", "")
        if tag in P03_MAP:
            items.append(dict(split="P03", label=P03_MAP[tag], file=f))
    return items


def build_embeddings(items, wm):
    if CACHE.exists():
        z = np.load(str(CACHE), allow_pickle=True)
        if int(z["n"]) == len(items) and z["files"].tolist() == [it["file"] for it in items]:
            print("  复用嵌入缓存")
            return z["emb"], z["y"], z["seg"]
    embs, ys, segs = [], [], []
    for i, it in enumerate(items):
        try:
            ts, rssi, amp, ph = load_csi_csv(it["file"])
        except Exception:
            continue
        for w in win_amp(amp):
            try:
                r = wm.predict(w)
            except Exception:
                continue
            e = r.get("embedding")
            if e is None:
                continue
            embs.append(np.asarray(e, np.float32))
            ys.append(it["label"])
            segs.append(f"{it['split']}|{it['file']}")
        if (i + 1) % 100 == 0:
            print(f"    已处理 {i+1}/{len(items)} 段", flush=True)
    emb = np.stack(embs) if embs else np.zeros((0, 128), np.float32)
    np.savez_compressed(CACHE, emb=emb, y=np.array(ys), seg=np.array(segs),
                        n=np.array(len(items)), files=np.array([it["file"] for it in items]))
    return emb, np.array(ys), np.array(segs)


def fit_head(X, y, classes):
    """闭式解 softmax 回归（L2 正则），返回 (coef, intercept, classes)。"""
    from sklearn.linear_model import LogisticRegression
    mu = X.mean(0); sd = X.std(0) + 1e-8
    Xn = (X - mu) / sd
    clf = LogisticRegression(max_iter=2000, C=1.0)
    clf.fit(Xn, y)
    return clf, mu, sd, list(clf.classes_)


def predict(clf, mu, sd, X, classes):
    Xn = (X - mu) / sd
    p = clf.predict_proba(Xn)
    idx = [classes.index(c) for c in clf.classes_]
    out = np.zeros((X.shape[0], len(classes)), np.float32)
    out[:, idx] = p
    return out


def seg_level_acc(pred_probs, y_true, seg_ids, classes):
    """段级多数票准确率。"""
    cidx = {c: i for i, c in enumerate(classes)}
    by_seg = defaultdict(list)
    for i, s in enumerate(seg_ids):
        by_seg[s].append(i)
    correct, total = 0, 0
    for s, idxs in by_seg.items():
        votes = pred_probs[idxs].sum(0)
        pred = classes[int(np.argmax(votes))]
        truth = y_true[idxs[0]]
        total += 1
        if pred == truth:
            correct += 1
    return correct / max(1, total), correct, total


def main():
    print("加载骨干…", flush=True)
    wm = Watchman(use_ensemble=False)
    items = collect_segments()
    print(f"  段数: {len(items)}（P1 {sum(1 for x in items if x['split']=='P1')} / "
          f"P2 {sum(1 for x in items if x['split']=='P2')} / "
          f"P03 {sum(1 for x in items if x['split']=='P03')}）", flush=True)

    emb, y, seg = build_embeddings(items, wm)
    print(f"  窗口数: {len(emb)}", flush=True)

    rng = np.random.RandomState(SEED)
    result = {"protocol": {
        "unit": "segment", "window": WIN, "stride": STRIDE,
        "feature": "frozen backbone 128-d embedding",
        "classifier": "multinomial logistic regression (C=1.0)",
        "repeats": REPEATS, "ks": KS,
        "metric": "segment-level majority vote accuracy",
    }}

    # ── E-A：P1+P2 内部固定留出 ──────────────────────────────
    old_mask = np.array([s.startswith(("P1|", "P2|")) for s in seg])
    old_segs = np.unique(seg[old_mask])
    rng.shuffle(old_segs)
    n_hold = max(1, int(round(len(old_segs) * 0.25)))
    hold_segs = set(old_segs[:n_hold])
    test_idx = np.array([i for i, s in enumerate(seg) if s in hold_segs])
    pool_segs = [s for s in old_segs if s not in hold_segs]
    # 训练特征头用"池内全部段"
    pool_idx = np.array([i for i, s in enumerate(seg) if s in set(pool_segs)])
    classes = sorted(set(y[old_mask]))
    print(f"\nE-A: 留出 {len(hold_segs)} 段 / 池 {len(pool_segs)} 段 / 类别 {len(classes)}", flush=True)

    ea = {}
    for K in KS:
        accs = []
        for rep in range(REPEATS):
            if K == 0:
                train_idx = pool_idx
                adapt_segs = set()
            else:
                sel = []
                by_cls = defaultdict(list)
                for s in pool_segs:
                    by_cls[y[[i for i, ss in enumerate(seg) if ss == s][0]]].append(s)
                for c, lst in by_cls.items():
                    rng2 = np.random.RandomState(SEED + rep)
                    take = min(K, len(lst))
                    sel.extend(rng2.choice(lst, take, replace=False))
                adapt_segs = set(sel)
                train_idx = np.array([i for i, s in enumerate(seg) if s in adapt_segs])
                if len(train_idx) == 0:
                    continue
            try:
                clf, mu, sd, cls = fit_head(emb[train_idx], y[train_idx], classes)
                p = predict(clf, mu, sd, emb[test_idx], classes)
                acc, c, t = seg_level_acc(p, y[test_idx], seg[test_idx], classes)
                accs.append(acc)
            except Exception as e:  # noqa: BLE001
                print(f"    K={K} rep={rep} 失败: {e}")
        ea[f"K{K}"] = {"mean": round(float(np.mean(accs)), 4) if accs else None,
                       "std": round(float(np.std(accs)), 4) if accs else None,
                       "n": len(accs)}
        print(f"  K={K:2d}: {ea[f'K{K}']['mean']} ± {ea[f'K{K}']['std']}", flush=True)
    result["E_A_fixed_holdout"] = ea

    # ── E-B：训练 P1+P2，测试 P03 ────────────────────────────
    p03_mask = np.array([s.startswith("P03|") for s in seg])
    p03_segs = np.unique(seg[p03_mask])
    print(f"\nE-B: P03 段数 {len(p03_segs)}", flush=True)
    eb = {}
    if len(p03_segs) > 0:
        # 零样本：只用 P1+P2 全部训练
        try:
            clf, mu, sd, cls = fit_head(emb[old_mask], y[old_mask], classes)
            p = predict(clf, mu, sd, emb[p03_mask], classes)
            acc, c, t = seg_level_acc(p, y[p03_mask], seg[p03_mask], classes)
            eb["zero_shot"] = {"acc": round(float(acc), 4), "ratio": f"{c}/{t}"}
            print(f"  零样本(仅 P1+P2 训练 → P03 测试): {acc:.4f} ({c}/{t})", flush=True)
        except Exception as e:  # noqa: BLE001
            eb["zero_shot"] = {"error": str(e)}

        # 校准曲线：从 P03 抽 K 段适配，测试剩余 P03 段
        eb["calib"] = {}
        for K in KS:
            if K == 0:
                continue
            accs = []
            for rep in range(REPEATS):
                rng3 = np.random.RandomState(SEED + rep)
                by_cls = defaultdict(list)
                for s in p03_segs:
                    idx0 = [i for i, ss in enumerate(seg) if ss == s][0]
                    by_cls[y[idx0]].append(s)
                sel = []
                for c_, lst in by_cls.items():
                    take = min(K, len(lst))
                    sel.extend(rng3.choice(lst, take, replace=False))
                adapt_segs = set(sel)
                test_segs = set(p03_segs) - adapt_segs
                if not test_segs or not adapt_segs:
                    continue
                tr = np.array([i for i, s in enumerate(seg) if s in adapt_segs])
                te = np.array([i for i, s in enumerate(seg) if s in test_segs])
                # 用 P1+P2 + 适配段联合训练，测试剩余 P03
                tr_all = np.concatenate([np.where(old_mask)[0], tr])
                cls2 = sorted(set(y[tr_all]))
                clf2, mu2, sd2, _ = fit_head(emb[tr_all], y[tr_all], cls2)
                p2 = predict(clf2, mu2, sd2, emb[te], cls2)
                acc, c, t = seg_level_acc(p2, y[te], seg[te], cls2)
                accs.append(acc)
            eb["calib"][f"K{K}"] = {
                "mean": round(float(np.mean(accs)), 4) if accs else None,
                "std": round(float(np.std(accs)), 4) if accs else None,
                "n": len(accs)}
            print(f"  P03 校准 K={K:2d}: {eb['calib'][f'K{K}']['mean']} "
                  f"± {eb['calib'][f'K{K}']['std']}", flush=True)
    result["E_B_cross_room"] = eb

    out = RAW / "paper_experiments.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已写 {out}")


if __name__ == "__main__":
    main()
