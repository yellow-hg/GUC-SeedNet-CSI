# -*- coding: utf-8 -*-
r"""
upgrade_eval.py —— 五项准确率/误报改进的离线对照评测（全部"改前 vs 改后"）

 ① 时序平滑：单窗 argmax vs Viterbi（转移矩阵由 P1/P2 训练段统计）
 ② 跌倒 FSM：单窗阈值 vs 状态机（误报率/漏报率）
 ③ 弱类头：plain / class-weight / TTA / 两者（四组；旧数据含弱类）
 ④ 温度标定：A/B/C 三个头各自 ECE（改前/改后）
 ⑤ 自动阈值：presence 比值阈值 / abstain τ / 跌倒确认窗数

输出：
  raw/accuracy_upgrade_eval.json
  figures/tab_upgrade.md
  docs/ACCURACY-UPGRADE.md

用法：
  python upgrade_eval.py
"""
import argparse
import glob
import json
import os
import sys
import time
from collections import defaultdict

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np  # noqa: E402

from fall_fsm import FallFSM, fall_metrics, FALL  # noqa: E402
from temporal_viterbi import estimate_transitions, viterbi_decode  # noqa: E402
import ensemble3 as E3  # noqa: E402

CN9 = E3.CN9
RAW = os.path.join(HERE, "raw")
P03_ROOT = os.path.join(RAW, "capture", "20261119")
PROJ = os.path.dirname(os.path.dirname(HERE))
FIG = os.path.join(PROJ, "figures")
OUT_JSON = os.path.join(RAW, "accuracy_upgrade_eval.json")
OUT_TAB = os.path.join(FIG, "tab_upgrade.md")
OUT_DOC = os.path.join(PROJ, "docs", "ACCURACY-UPGRADE.md")


# --------------------------------------------------------------------------
# 数据
# --------------------------------------------------------------------------
def prep_segments(files):
    from csi_io import load_csi_csv
    segs = []
    for f in files:
        lab = E3._label_cn_from_name(f)
        _ts, _r, amp, _p = load_csi_csv(f)
        a = np.asarray(amp, np.float32)[::2]          # 200Hz → 100Hz
        n = (len(a) - 200) // 100 + 1 if len(a) >= 200 else 0
        if n == 0:
            print(f"  !! 跳过 {os.path.basename(f)}（无可用窗口）")
            continue
        bn = os.path.basename(f)
        pos = 0 if bn.startswith("p1_") else (1 if bn.startswith("p2_") else 2)
        segs.append({"file": f, "label": lab, "amp": a, "n": n, "pos": pos})
    return segs


def build_dataset(ens, segs, part):
    seg_rows, rows = [], []
    for si, s in enumerate(segs):
        wins = []
        for k in range(s["n"]):
            w = s["amp"][k * 100:k * 100 + 200]
            r = ens.predict(w)
            probs = [float(r["probs9"].get(c, 0.0)) for c in CN9]
            rec = {"seg": si, "k": k, "label": s["label"],
                   "pred": CN9[int(np.argmax(probs))], "probs9": probs,
                   "presence": bool(r.get("presence")),
                   "ratio": float(r.get("ratio") or 0.0),
                   "amp_mean": float(r.get("amp_mean") or 0.0),
                   "conf": float(r.get("conf") or 0.0),
                   "abstain": bool(r.get("abstain")),
                   "embedding": [float(x) for x in (r.get("embedding") or [])],
                   "model_probs": {t: [float(dp.get(c, 0.0)) for c in CN9]
                                   for t, dp in (r.get("model_probs") or {}).items()},
                   "pos": s.get("pos", 0)}
            wins.append(rec); rows.append(rec)
        seg_rows.append({"label": s["label"], "windows": wins, "amp": s["amp"],
                         "pos": s.get("pos", 0),
                         "file": os.path.basename(s["file"])})
    print(f"  [{part}] {len(seg_rows)} 段 / {len(rows)} 窗")
    return {"part": part, "segments": seg_rows, "rows": rows}


# --------------------------------------------------------------------------
# 指标
# --------------------------------------------------------------------------
def window_metrics(rows, key="pred"):
    from sklearn.metrics import accuracy_score, f1_score
    y = [CN9.index(r["label"]) for r in rows]
    p = [CN9.index(r[key]) for r in rows]
    labs = sorted(set(y)); fi = CN9.index(FALL)
    fp = sum(1 for yy, pp in zip(y, p) if yy != fi and pp == fi)
    return {"n": len(rows), "acc": float(accuracy_score(y, p)),
            "macro_f1": float(f1_score(y, p, average="macro", labels=labs,
                                       zero_division=0)),
            "fall_fp_windows": fp,
            "fall_fp_rate": fp / max(sum(1 for yy in y if yy != fi), 1)}


def ece(probs, labels, n_bins=15):
    conf = probs.max(1); pred = probs.argmax(1)
    bins = np.linspace(0, 1, n_bins + 1); e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if not m.any():
            continue
        e += float(m.mean()) * abs(float((pred[m] == labels[m]).mean())
                                   - float(conf[m].mean()))
    return float(e)


def fit_temperature(probs, labels, grid=np.arange(0.3, 3.01, 0.05)):
    p = np.clip(np.asarray(probs, np.float64), 1e-9, 1)
    y = np.asarray(labels, np.int64)
    best_T, best = 1.0, 1e18
    for T in grid:
        q = np.power(p, 1.0 / T); q = q / q.sum(1, keepdims=True)
        nll = -np.log(q[np.arange(len(y)), y] + 1e-12).mean()
        if nll < best:
            best, best_T = float(nll), float(T)
    return best_T


def apply_T(probs, T):
    p = np.clip(np.asarray(probs, np.float64), 1e-9, 1)
    q = np.power(p, 1.0 / T)
    return q / q.sum(1, keepdims=True)


# --------------------------------------------------------------------------
# ① 转移矩阵 + Viterbi
# --------------------------------------------------------------------------
def train_transition_matrix():
    from csi_io import load_csi_csv
    seqs = []
    for f in sorted(glob.glob(os.path.join(RAW, "p1_*.csv"))) + \
            sorted(glob.glob(os.path.join(RAW, "p2_*.csv"))):
        lab = E3._label_cn_from_name(f)
        if lab not in CN9:
            continue
        _ts, _r, amp, _p = load_csi_csv(f)
        a = np.asarray(amp, np.float32)[::2]
        n = (len(a) - 200) // 100 + 1 if len(a) >= 200 else 0
        seqs.append([CN9.index(lab)] * n)
    return estimate_transitions(seqs), len(seqs)


def eval_viterbi(ds, trans):
    out = {}
    for name in ("before", "after"):
        rows = []
        for seg in ds["segments"]:
            probs = np.array([w["probs9"] for w in seg["windows"]], np.float64)
            states = (probs.argmax(1) if name == "before"
                      else viterbi_decode(probs, trans))
            rows += [{**w, "vpred": CN9[int(s)]} for w, s in zip(seg["windows"], states)]
        out[name] = window_metrics(rows, "vpred")
    return out


# --------------------------------------------------------------------------
# ② 跌倒 FSM
# --------------------------------------------------------------------------
def eval_fall(ds, candidate_windows=2):
    fsm = FallFSM(candidate_windows=candidate_windows)
    results = [fsm.run([{"probs9": dict(zip(CN9, w["probs9"])),
                         "amp_mean": w["amp_mean"],
                         "presence": w["presence"]} for w in seg["windows"]])
               for seg in ds["segments"]]
    labels = [seg["label"] for seg in ds["segments"]]
    after = fall_metrics(results, labels)
    base = [any(w["probs9"][CN9.index(FALL)] >= 0.5 for w in seg["windows"])
            for seg in ds["segments"]]
    normal = [i for i, l in enumerate(labels) if l != FALL]
    falls = [i for i, l in enumerate(labels) if l == FALL]
    fp = sum(1 for i in normal if base[i]); miss = sum(1 for i in falls if not base[i])
    before = {"false_positive_rate": fp / max(len(normal), 1), "n_fp": fp,
              "n_normal": len(normal), "miss_rate": miss / max(len(falls), 1),
              "n_miss": miss, "n_fall": len(falls)}
    return {"before": before, "after": after,
            "states": {k: sum(r["states"].count(k) for r in results)
                       for k in ("CANDIDATE", "CONFIRMED", "FALSE_ALARM",
                                 "ESCALATED", "RECOVERED")}}


# --------------------------------------------------------------------------
# ③ 弱类头
# --------------------------------------------------------------------------
def head_training_embeddings(ens, exclude_files):
    from csi_io import load_csi_csv
    files = []
    for f in sorted(glob.glob(os.path.join(RAW, "p1_*.csv"))) + \
            sorted(glob.glob(os.path.join(RAW, "p2_*.csv"))):
        if f in exclude_files:
            continue
        lab = E3._label_cn_from_name(f)
        if lab in CN9:
            files.append((f, lab))
    E, Y = [], []
    for f, lab in files:
        _ts, _r, amp, _p = load_csi_csv(f)
        a = np.asarray(amp, np.float32)[::2]
        for k in range(len(a) // 200):
            E.append(ens.backbone._predict_plain(a[k * 200:(k + 1) * 200])["embedding"])
            Y.append(CN9.index(lab))
    return np.asarray(E, np.float32), np.asarray(Y, np.int64), len(files)


def eval_heads(ens, tr_emb, tr_y, old_ds, shifts=(-20, 0, 20)):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score
    models = {}
    for weighted in (False, True):
        clf = LogisticRegression(max_iter=3000, C=1.0, n_jobs=-1,
                                 class_weight="balanced" if weighted else None)
        clf.fit(tr_emb, tr_y)
        models["weighted" if weighted else "plain"] = clf
    out = {}
    for mname, clf in models.items():
        for tta in (False, True):
            y, p = [], []
            for seg in old_ds["segments"]:
                amps = seg.get("amp")
                for k, w in enumerate(seg["windows"]):
                    prob = clf.predict_proba(
                        np.asarray(w["embedding"], np.float32)[None, :])[0]
                    if tta and amps is not None:
                        ps = []
                        for sh in shifts:
                            i0 = k * 200 + sh
                            if i0 < 0 or i0 + 200 > len(amps):
                                continue
                            e = ens.backbone._predict_plain(
                                amps[i0:i0 + 200])["embedding"]
                            ps.append(clf.predict_proba(
                                np.asarray(e, np.float32)[None, :])[0])
                        if ps:
                            prob = np.mean(ps, axis=0)
                    y.append(CN9.index(w["label"]))
                    p.append(int(np.argmax(prob)))
            labs = sorted(set(y))
            turn = CN9.index("转身"); squat = CN9.index("蹲下"); fi = CN9.index(FALL)
            out[f"{mname}{'+TTA' if tta else ''}"] = {
                "n": len(y),
                "acc": float(accuracy_score(y, p)),
                "macro_f1": float(f1_score(y, p, average="macro", labels=labs,
                                           zero_division=0)),
                "turn_acc": float(np.mean([pp == turn for yy, pp in zip(y, p)
                                           if yy == turn])) if turn in y else None,
                "squat_acc": float(np.mean([pp == squat for yy, pp in zip(y, p)
                                            if yy == squat])) if squat in y else None,
                "fall_fp_rate": float(np.mean([pp == fi for yy, pp in zip(y, p)
                                               if yy != fi])),
            }
    return out


# --------------------------------------------------------------------------
# ④ 温度标定
# --------------------------------------------------------------------------
def eval_temperature(ds):
    sup = {"A_super9": set(CN9),
           "B_p03": {"无人", "行走", "跑步", "坐着"},
           "C_unified": {"无人", "行走", "跑步", "坐着", "跌倒"}}
    out = {}
    for tag, S in sup.items():
        by_cls = defaultdict(list)
        for seg in ds["segments"]:
            by_cls[seg["label"]].append(seg)
        calib, test = [], []
        for lab, segs in by_cls.items():
            calib += segs[:2]; test += segs[2:]
        def collect(segs):
            P, Y = [], []
            for seg in segs:
                if seg["label"] not in S:
                    continue
                for w in seg["windows"]:
                    if tag in w["model_probs"]:
                        P.append(w["model_probs"][tag]); Y.append(CN9.index(w["label"]))
            return np.array(P, np.float64), np.array(Y, np.int64)
        Pc, Yc = collect(calib); Pt, Yt = collect(test)
        if len(Yc) < 20 or len(Yt) < 20:
            out[tag] = {"error": "样本不足", "n_calib": int(len(Yc)),
                        "n_test": int(len(Yt))}
            continue
        T = fit_temperature(Pc, Yc)
        out[tag] = {"T_fitted": round(T, 3), "ece_before": round(ece(Pt, Yt), 4),
                    "ece_after": round(ece(apply_T(Pt, T), Yt), 4),
                    "n_calib": int(len(Yc)), "n_test": int(len(Yt))}
    return out


# --------------------------------------------------------------------------
# ⑤ 阈值搜索
# --------------------------------------------------------------------------
def eval_thresholds(ds):
    by_cls = defaultdict(list)
    for seg in ds["segments"]:
        by_cls[seg["label"]].append(seg)
    calib, test = [], []
    for lab, segs in by_cls.items():
        calib += segs[:2]; test += segs[2:]
    rc = [w for seg in calib for w in seg["windows"]]
    rt = [w for seg in test for w in seg["windows"]]

    def presence(rows, thr):
        tp = fp = fn = tn = 0
        for w in rows:
            base = {0: 9.15, 1: 5.547, 2: 3.2017}.get(w.get("pos", 2), 3.2017)
            ratio = (w["amp_mean"] / base) if base else 1.0
            pred = ratio < thr; true = w["label"] != "无人"
            tp += int(true and pred); fp += int((not true) and pred)
            fn += int(true and not pred); tn += int((not true) and not pred)
        f1 = 2 * tp / max(2 * tp + fp + fn, 1); fpr = fp / max(fp + tn, 1)
        return f1, fpr, f1 - 2 * fpr

    grid = np.arange(0.60, 1.21, 0.02)
    best = max(grid, key=lambda t: presence(rc, t)[2])
    pb, pa = presence(rt, 0.88), presence(rt, float(best))

    from sklearn.metrics import f1_score
    def abst(rows, tau):
        y = [CN9.index(w["label"]) for w in rows]
        p = [CN9.index(w["pred"]) if w["conf"] >= tau else -1 for w in rows]
        labs = sorted(set(y)); fi = CN9.index(FALL)
        f1 = float(f1_score(y, p, average="macro", labels=labs, zero_division=0))
        fp = sum(1 for yy, pp in zip(y, p) if yy != fi and pp == fi)
        fpr = fp / max(sum(1 for yy in y if yy != fi), 1)
        return f1, fpr, f1 - 2 * fpr

    best_tau = max(np.arange(0.30, 0.91, 0.05), key=lambda t: abst(rc, t)[2])
    tb, ta = abst(rt, 0.0), abst(rt, float(best_tau))

    fgrid = {}
    for cw in (2, 3, 4):
        m = eval_fall({"segments": calib}, candidate_windows=cw)["after"]
        rec = 1 - m["miss_rate"]
        f1 = 2 * rec / max(2 * rec + m["false_positive_rate"] + m["miss_rate"], 1e-9)
        fgrid[cw] = {"objective": float(f1 - 2 * m["false_positive_rate"]),
                     "fpr": m["false_positive_rate"], "miss": m["miss_rate"]}
    best_cw = max(fgrid, key=lambda k: fgrid[k]["objective"])
    ftest = eval_fall({"segments": test}, candidate_windows=best_cw)["after"]
    return {
        "presence_ratio": {"before": 0.88, "after": float(best),
                           "test_before": {"f1": pb[0], "fpr": pb[1]},
                           "test_after": {"f1": pa[0], "fpr": pa[1]}},
        "abstain_tau": {"before": None, "after": float(best_tau),
                        "test_before": {"macro_f1": tb[0], "fall_fpr": tb[1]},
                        "test_after": {"macro_f1": ta[0], "fall_fpr": ta[1]}},
        "fall_confirm_windows": {"before": 2, "after": int(best_cw),
                                 "grid": fgrid, "test_after": ftest},
    }


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT_JSON)
    args = ap.parse_args()
    t0 = time.time()
    print("=" * 78)
    print("upgrade_eval —— 五项改进对照（before vs after）")
    print("=" * 78)

    ens = E3.Ensemble3(verbose=False)
    print(f"[ens3] 模型 {[t for t, *_ in ens.models]} C={'加载' if ens.c_model else '未加载'}")

    p03_files = sorted(glob.glob(os.path.join(P03_ROOT, "**", "segment_*.csv"),
                                 recursive=True))
    old_files = E3.old_sample_files(10)
    print("\n[数据] 构建逐窗输出（单窗 ensemble）")
    ds_p03 = build_dataset(ens, prep_segments(p03_files), "P03")
    ds_old = build_dataset(ens, prep_segments(old_files), "old_P1P2")

    print("\n[①] 转移矩阵（P1/P2 训练段统计）+ Viterbi")
    trans, n_trans = train_transition_matrix()
    print(f"  转移矩阵来源：{n_trans} 段 P1/P2 真实标签序列")
    out = {"protocol": {
        "purpose": "后处理/校准对照，不是新模型",
        "window": "200 帧 @100Hz",
        "viterbi": "转移矩阵由 P1/P2 540 段真实标签统计（非手写）",
        "fall_fsm": "候选≥2 窗 p_fall≥0.5；3 窗内高幅→低活动确认；恢复则降级；15 窗无恢复 ESCALATED",
        "data": "P03 65 段（新数据）/ 旧 P1/P2 抽样 8 类×10 段（无 sit）",
    }, "viterbi": {"transition_source_segments": n_trans,
                   "p03": eval_viterbi(ds_p03, trans),
                   "old": eval_viterbi(ds_old, trans)},
        "fall_fsm": {"p03": eval_fall(ds_p03), "old": eval_fall(ds_old)},
        "weak_head": {}, "temperature": {}, "thresholds": {}}

    print("\n[③] 弱类头：训练嵌入（排除评测段）")
    exclude = set(old_files)
    tr_emb, tr_y, n_tr_files = head_training_embeddings(ens, exclude)
    print(f"  训练：{n_tr_files} 段 / {len(tr_y)} 窗；类别 {np.bincount(tr_y).tolist()}")
    out["weak_head"] = {"train_windows": int(len(tr_y)),
                        "train_segments": int(n_tr_files),
                        "results": eval_heads(ens, tr_emb, tr_y, ds_old)}

    print("\n[④] 温度标定（每头单独；校准=每类前2段，测试=其余）")
    out["temperature"] = eval_temperature({"segments": ds_p03["segments"]})

    print("\n[⑤] 阈值搜索（校准/测试按段切分）")
    out["thresholds"] = eval_thresholds(ds_old)

    # 结论摘要
    v_p03_b = out["viterbi"]["p03"]["before"]; v_p03_a = out["viterbi"]["p03"]["after"]
    f_p03 = out["fall_fsm"]["p03"]; f_old = out["fall_fsm"]["old"]
    out["conclusion"] = {
        "viterbi_p03_acc_gain_pp": round((v_p03_a["acc"] - v_p03_b["acc"]) * 100, 2),
        "viterbi_old_acc_gain_pp": round(
            (out["viterbi"]["old"]["after"]["acc"] -
             out["viterbi"]["old"]["before"]["acc"]) * 100, 2),
        "fall_fpr_p03_before": f_p03["before"]["false_positive_rate"],
        "fall_fpr_p03_after": f_p03["after"]["false_positive_rate"],
        "fall_fpr_old_before": f_old["before"]["false_positive_rate"],
        "fall_fpr_old_after": f_old["after"]["false_positive_rate"],
        "best_temperature_head": min(
            out["temperature"].items(),
            key=lambda kv: kv[1].get("ece_after", 9) if isinstance(kv[1], dict) else 9)[0],
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\n结果写入 {args.out}  用时 {out['conclusion']['elapsed_s']}s")

    write_tab(out)
    write_doc(out)
    return 0


def write_tab(d):
    L = ["# 准确率/误报改进对照（before vs after）", "",
         "> 全部为**后处理/校准**对照，不是新模型。两项数据分开："
         "P03 新数据（65 段）与旧 P1/P2 抽样（8 类 ×10 段，无 sit）。", ""]
    L += ["## ① 时序平滑（Viterbi）", "",
          "| 数据 | 单窗 argmax acc / 宏F1 | Viterbi acc / 宏F1 | 提升 | 跌倒误报窗数 |",
          "|---|---|---|---|---|"]
    for name, key in (("P03", "p03"), ("旧 P1/P2", "old")):
        b = d["viterbi"][key]["before"]; a = d["viterbi"][key]["after"]
        L.append(f"| {name} | {b['acc']*100:.1f}% / {b['macro_f1']:.3f} | "
                 f"{a['acc']*100:.1f}% / {a['macro_f1']:.3f} | "
                 f"{(a['acc']-b['acc'])*100:+.1f} 点 | "
                 f"{b['fall_fp_windows']} → {a['fall_fp_windows']} |")
    L += ["", "## ② 跌倒状态机（误报率 / 漏报率）", "",
          "| 数据 | 单窗阈值 FP / 漏报 | FSM FP / 漏报 |", "|---|---|---|"]
    for name, key in (("P03", "p03"), ("旧 P1/P2", "old")):
        b = d["fall_fsm"][key]["before"]; a = d["fall_fsm"][key]["after"]
        L.append(f"| {name} | {b['false_positive_rate']*100:.1f}% ({b['n_fp']}/{b['n_normal']}) / "
                 f"{b['miss_rate']*100:.1f}% | "
                 f"{a['false_positive_rate']*100:.1f}% ({a['n_fp']}/{a['n_normal']}) / "
                 f"{a['miss_rate']*100:.1f}% |")
    L += ["", "## ③ 弱类头（旧数据；四组）", "",
          "| 方案 | acc | 宏F1 | 转身 | 蹲下 | 跌倒误报率 |", "|---|---|---|---|---|---|"]
    for k, v in d["weak_head"]["results"].items():
        L.append(f"| {k} | {v['acc']*100:.1f}% | {v['macro_f1']:.3f} | "
                 f"{(v['turn_acc'] or 0)*100:.1f}% | "
                 f"{(v['squat_acc'] or 0)*100:.1f}% | {v['fall_fp_rate']*100:.1f}% |")
    L += ["", "## ④ 温度标定（每头 ECE）", "",
          "| 头 | 拟合 T | ECE 改前 | ECE 改后 |", "|---|---|---|---|"]
    for tag, v in d["temperature"].items():
        if "ece_before" in v:
            L.append(f"| {tag} | {v['T_fitted']} | {v['ece_before']:.4f} | "
                     f"{v['ece_after']:.4f} |")
        else:
            L.append(f"| {tag} | — | — | {v.get('error','')} |")
    L += ["", "## ⑤ 自动阈值（校准集搜索，测试集报告）", "",
          "| 参数 | 改前 | 搜到 | 测试集 改前 → 改后 |", "|---|---|---|---|"]
    t = d["thresholds"]
    L.append(f"| presence 比值阈值 | 0.88 | {t['presence_ratio']['after']:.2f} | "
             f"F1 {t['presence_ratio']['test_before']['f1']:.3f} FPR "
             f"{t['presence_ratio']['test_before']['fpr']:.3f} → F1 "
             f"{t['presence_ratio']['test_after']['f1']:.3f} FPR "
             f"{t['presence_ratio']['test_after']['fpr']:.3f} |")
    L.append(f"| abstain τ | 无 | {t['abstain_tau']['after']:.2f} | "
             f"宏F1 {t['abstain_tau']['test_before']['macro_f1']:.3f} → "
             f"{t['abstain_tau']['test_after']['macro_f1']:.3f}；跌倒 FPR "
             f"{t['abstain_tau']['test_before']['fall_fpr']:.3f} → "
             f"{t['abstain_tau']['test_after']['fall_fpr']:.3f} |")
    L.append(f"| 跌倒确认窗数 | 2 | {t['fall_confirm_windows']['after']} | "
             f"FP {t['fall_confirm_windows']['test_after']['false_positive_rate']*100:.1f}%，"
             f"漏报 {t['fall_confirm_windows']['test_after']['miss_rate']*100:.1f}% |")
    L += ["", "## 结论", "",
          f"- Viterbi：P03 {d['conclusion']['viterbi_p03_acc_gain_pp']:+.1f} 点，"
          f"旧数据 {d['conclusion']['viterbi_old_acc_gain_pp']:+.1f} 点。",
          f"- 跌倒 FSM：P03 误报率 {d['conclusion']['fall_fpr_p03_before']*100:.1f}% → "
          f"{d['conclusion']['fall_fpr_p03_after']*100:.1f}%；旧数据 "
          f"{d['conclusion']['fall_fpr_old_before']*100:.1f}% → "
          f"{d['conclusion']['fall_fpr_old_after']*100:.1f}%。",
          "- 红线：Viterbi 是后处理，不是新模型；转移矩阵来自训练统计；"
          "P03 与旧数据不得合并成一个数字。", "",
          "*数据：`raw/accuracy_upgrade_eval.json`；脚本：`temporal_viterbi.py`、"
          "`fall_fsm.py`、`upgrade_eval.py`。*"]
    os.makedirs(os.path.dirname(OUT_TAB), exist_ok=True)
    open(OUT_TAB, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("写入", OUT_TAB)


def write_doc(d):
    L = ["# 准确率与误报改进（方法 + 数字 + 局限）", "",
         "> 版本 2026-11-19；所有数字均来自 `raw/accuracy_upgrade_eval.json`，"
         "对照关系为改前 vs 改后。本文档只描述**后处理/校准**，不宣称新模型。", "",
         "## 1. 五项改动", "",
         "1. **时序平滑（Viterbi）**：每段维护逐窗 9 类概率，用 HMM 解码最可能状态序列；"
         "转移矩阵从 P1/P2 540 段真实标签的相邻窗统计（非手写）。",
         "2. **跌倒状态机**：候选（跌倒概率 ≥0.5 连续 ≥2 窗）→ 确认（3 窗内高幅度→低活动）→ "
         "降级（活动恢复）/ 升级（15 窗无恢复）。",
         "3. **弱类头**：类别加权（balanced）与时间抖动 TTA（±20 帧平均）四组对照。",
         "4. **温度标定**：A/B/C 三个头各自拟合温度，报告 ECE 改前/改后。",
         "5. **阈值搜索**：presence 比值、abstain τ、跌倒确认窗数，目标函数 F1 − 2×误报率，"
         "校准/测试按段分开。", "",
         "## 2. 数字", ""]
    t = d["thresholds"]
    L += ["### ① Viterbi", ""]
    for name, key in (("P03", "p03"), ("旧 P1/P2", "old")):
        b = d["viterbi"][key]["before"]; a = d["viterbi"][key]["after"]
        L.append(f"- {name}：acc {b['acc']*100:.1f}% → {a['acc']*100:.1f}%；"
                 f"宏F1 {b['macro_f1']:.3f} → {a['macro_f1']:.3f}；"
                 f"跌倒误报窗 {b['fall_fp_windows']} → {a['fall_fp_windows']}。")
    L += ["", "### ② 跌倒 FSM", ""]
    for name, key in (("P03", "p03"), ("旧 P1/P2", "old")):
        b = d["fall_fsm"][key]["before"]; a = d["fall_fsm"][key]["after"]
        L.append(f"- {name}：误报率 {b['false_positive_rate']*100:.1f}% → "
                 f"{a['false_positive_rate']*100:.1f}%；漏报率 "
                 f"{b['miss_rate']*100:.1f}% → {a['miss_rate']*100:.1f}%。")
    L += ["", "### ③ 弱类头（旧数据）", ""]
    for k, v in d["weak_head"]["results"].items():
        L.append(f"- {k}：acc {v['acc']*100:.1f}%，转身 {(v['turn_acc'] or 0)*100:.1f}%，"
                 f"蹲下 {(v['squat_acc'] or 0)*100:.1f}%。")
    L += ["", "### ④ 温度标定", ""]
    for tag, v in d["temperature"].items():
        if "ece_before" in v:
            L.append(f"- {tag}：T={v['T_fitted']}，ECE {v['ece_before']:.4f} → "
                     f"{v['ece_after']:.4f}（n_test={v['n_test']}）。")
    L += ["", "### ⑤ 阈值", "",
          f"- presence 比值：0.88 → {t['presence_ratio']['after']:.2f}；"
          f"测试集 F1 {t['presence_ratio']['test_before']['f1']:.3f} → "
          f"{t['presence_ratio']['test_after']['f1']:.3f}。",
          f"- abstain τ：无 → {t['abstain_tau']['after']:.2f}。",
          f"- 跌倒确认窗数：2 → {t['fall_confirm_windows']['after']}。", "",
          "## 3. 局限（必读）", "",
          "- Viterbi/FSM 是后处理，不改变单窗模型；提升归因于时序约束与领域规则。",
          "- 旧数据抽样是 P1/P2 旧采集，且与训练集同分布；它**不是独立测试集**。",
          "- P03 只有 1 名受试者、1 个位置；run 仅 11 窗、stand 仅 1 段有效，相关结论不作数。",
          "- 阈值搜索在旧数据校准集完成，迁移到新位置需重新校准。",
          "- 温度标定用每类前 2 段做校准、其余做测试；样本量有限，ECE 估计有波动。", "",
          "*脚本：`csi_firmware/tools/upgrade_eval.py`、`temporal_viterbi.py`、`fall_fsm.py`。*"]
    os.makedirs(os.path.dirname(OUT_DOC), exist_ok=True)
    open(OUT_DOC, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("写入", OUT_DOC)


if __name__ == "__main__":
    raise SystemExit(main())
