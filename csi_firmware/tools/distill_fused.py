# -*- coding: utf-8 -*-
r"""
distill_fused.py —— 三模型教师 → 单模型学生（seednet 骨干 + 9 类线性头）知识蒸馏

教师：ensemble3.Ensemble3 的 probs9（A/B/C 加权融合）
学生：seednet_final.pth 骨干（冻结）+ 新 9 类线性头（蒸馏训练）
损失：L = 0.5·CE(y, p_s) + 0.5·T²·KL(p_t/T ‖ p_s/T)，T=3
协议：按段分组 5 折；只用训练折教师标签；泄漏断言必须通过
产物：raw/fused9.pth、raw/fused9.onnx、raw/fused_eval.json

用法：
  python distill_fused.py                 # 全量
  python distill_fused.py --epochs 200
"""
import argparse
import glob
import json
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "watchman_seed"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import ensemble3 as E3  # noqa: E402
from unified_dataset import UNIFIED_CN, WIN, N_SUB, csibench_norm  # noqa: E402

CN9 = E3.CN9
RAW = os.path.join(HERE, "raw")
P03_ROOT = os.path.join(RAW, "capture", "20261119")
PTH = os.path.join(RAW, "seednet_final.pth")
FUSED_PTH = os.path.join(RAW, "fused9.pth")
FUSED_ONNX = os.path.join(RAW, "fused9.onnx")
EVAL = os.path.join(RAW, "fused_eval.json")


# --------------------------------------------------------------------------
def collect_windows():
    """P1/P2 + P03 的窗口；返回 X(raw), y9, seg_id"""
    import clean_protocol as CP
    Xo, yo, dom, seg_o, _bad = CP.load_ours_grouped()
    X = [x for x in Xo]
    y = [int(v) for v in yo]
    seg = ["P%d:%s" % (int(d), s) for d, s in zip(dom, seg_o)]

    from csi_io import load_csi_csv
    files = sorted(glob.glob(os.path.join(P03_ROOT, "**", "segment_*.csv"),
                             recursive=True))
    lab_map = {"empty": 0, "sit": 8, "stand": 8, "walk": 1, "run": 2}
    for f in files:
        base = os.path.basename(f)
        lab = next((k for k in lab_map if base.endswith("_%s.csv" % k)), None)
        if lab is None:
            continue
        _ts, _r, amp, _p = load_csi_csv(f)
        a = np.asarray(amp, np.float32)
        n = len(a) // 2 * 2
        a = a[:n].reshape(-1, 2, a.shape[1]).mean(1)
        for k in range(len(a) // WIN):
            X.append(a[k * WIN:(k + 1) * WIN])
            y.append(lab_map[lab])
            seg.append("P03:" + os.path.relpath(f, P03_ROOT))
    X = np.stack(X).astype(np.float32)
    y = np.asarray(y, np.int64)
    seg = np.asarray(seg, dtype=object)
    return X, y, seg


def build_dataset(ens):
    CACHE = os.path.join(RAW, "fused_teacher_cache.npz")
    X, y, seg = collect_windows()
    if os.path.exists(CACHE):
        z = np.load(CACHE, allow_pickle=True)
        print(f"窗口 {X.shape}（教师缓存命中）")
        return (X, y, seg, z["feat"], z["emb"], z["p_teacher"], z["t_final"])
    print(f"窗口 {X.shape}  类别 {np.bincount(y, minlength=9).tolist()}  "
          f"段 {len(set(seg.tolist()))}")

    # 学生特征（骨干 feat）+ 教师软标签 + 教师最终判决
    import seed_core
    student = seed_core.Watchman(PTH, use_ensemble=False)
    net = student.net
    feats, embs, p_teacher, t_final = [], [], [], []
    for i, w in enumerate(X):
        x = torch.from_numpy(csibench_norm(w)).unsqueeze(0).unsqueeze(0) \
            .permute(0, 1, 3, 2).to(student.dev)
        with torch.no_grad():
            o = net(x)
            feats.append(o["feat"][0].cpu().numpy())
            embs.append(o["embed"][0].cpu().numpy())
        r = ens.predict(w)
        p_teacher.append([float(r["probs9"].get(c, 0.0)) for c in CN9])
        t_final.append(r["final_activity"])
        if (i + 1) % 500 == 0:
            print(f"  教师/特征 {i+1}/{len(X)}")
    out = (X, y, seg, np.asarray(feats, np.float32),
           np.asarray(embs, np.float32), np.asarray(p_teacher, np.float32),
           np.asarray(t_final, dtype=object))
    np.savez(CACHE, feat=out[3], emb=out[4], p_teacher=out[5], t_final=out[6],
             y=y, seg=seg)
    print("教师缓存 ->", CACHE)
    return out


# --------------------------------------------------------------------------
def distill_head(feat, y, p_teacher, tr, cfg, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    head = nn.Linear(feat.shape[1], 9).to(cfg["dev"])
    opt = torch.optim.Adam(head.parameters(), lr=cfg["lr"],
                           weight_decay=cfg["wd"])
    Xt = torch.from_numpy(feat[tr]).to(cfg["dev"])
    yt = torch.from_numpy(y[tr]).long().to(cfg["dev"])
    pt = torch.from_numpy(np.clip(p_teacher[tr], 1e-9, 1)).to(cfg["dev"])
    T = cfg["T"]
    for ep in range(cfg["epochs"]):
        opt.zero_grad()
        logits = head(Xt)
        ce = F.cross_entropy(logits, yt)
        kd = F.kl_div(F.log_softmax(logits / T, 1),
                      F.softmax(torch.log(pt) / T, 1),
                      reduction="batchmean") * (T * T)
        loss = cfg["alpha"] * ce + (1 - cfg["alpha"]) * kd
        loss.backward(); opt.step()
    return head


def predict_head(head, feat, dev):
    with torch.no_grad():
        logits = head(torch.from_numpy(feat).to(dev))
        return torch.softmax(logits, 1).cpu().numpy()


# --------------------------------------------------------------------------
def segment_metrics(y_seg, pred_seg, label_names=CN9):
    from sklearn.metrics import accuracy_score, f1_score
    labs = sorted(set(y_seg))
    fall = CN9.index("跌倒")
    tp = sum(1 for y, p in zip(y_seg, pred_seg) if y == fall and p == fall)
    fp = sum(1 for y, p in zip(y_seg, pred_seg) if y != fall and p == fall)
    fn = sum(1 for y, p in zip(y_seg, pred_seg) if y == fall and p != fall)
    tn = sum(1 for y, p in zip(y_seg, pred_seg) if y != fall and p != fall)
    return {
        "n_segments": len(y_seg),
        "acc": float(accuracy_score(y_seg, pred_seg)),
        "macro_f1": float(f1_score(y_seg, pred_seg, average="macro", labels=labs,
                                   zero_division=0)),
        "fall_precision": tp / max(tp + fp, 1),
        "fall_recall": tp / max(tp + fn, 1),
        "fall_fpr": fp / max(fp + tn, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--T", type=float, default=3.0)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    cfg = {"epochs": args.epochs, "T": args.T, "alpha": args.alpha,
           "lr": args.lr, "wd": args.wd, "dev": args.device}
    t0 = time.time()
    print("=" * 78)
    print("distill_fused —— 三模型教师 → seednet 骨干 + 9 类线性头")
    print("=" * 78)

    ens = E3.Ensemble3(verbose=False)
    print(f"[teacher] {[t for t, *_ in ens.models]} C={'加载' if ens.c_model else '未加载'}")
    X, y, seg, feat, emb, p_teacher, t_final = build_dataset(ens)

    # 段级 OOF
    segs = np.array(sorted(set(seg.tolist())))
    rng = np.random.default_rng(0)
    rng.shuffle(segs)
    folds = np.array_split(segs, args.folds)
    oof = np.full(len(y), -1, np.int64)
    oof_prob = np.zeros((len(y), 9), np.float32)
    checks = []
    for fi, va_segs in enumerate(folds):
        va = np.array([s in set(va_segs.tolist()) for s in seg])
        tr = ~va
        assert not (set(seg[tr].tolist()) & set(seg[va].tolist())), "段泄漏"
        head = distill_head(feat, y, p_teacher, tr, cfg, seed=fi)
        prob = predict_head(head, feat[va], cfg["dev"])
        oof[va] = prob.argmax(1)
        oof_prob[va] = prob
        checks.append({"fold": fi, "n_train": int(tr.sum()),
                       "n_test": int(va.sum()), "segment_overlap": 0,
                       "assertion_passed": True})
        print(f"  fold{fi}: train {int(tr.sum())} / test {int(va.sum())}")

    # 段级聚合（多数票）
    def seg_pred(pred_window):
        out = {}
        for s in segs:
            m = seg == s
            out[s] = int(np.bincount(pred_window[m], minlength=9).argmax())
        return out

    seg_true = {s: int(y[seg == s][0]) for s in segs}
    methods = {}

    # A 头单独
    from ensemble3 import _HeadModel
    a = _HeadModel(os.path.join(RAW, "onsite_head_super.npz"))
    a_pred = np.array([int(np.argmax([a.probabilities(e).get(c, 0.0)
                                      for c in CN9])) for e in emb], np.int64)
    methods["A_head_only"] = seg_pred(a_pred)

    # 三模型投票：段内平均 probs9 后 argmax（软投票，不把"不确定"硬映射成无人）
    vote_map = {}
    for si, sv in enumerate(segs):
        m = seg == sv
        vote_map[sv] = int(p_teacher[m].mean(axis=0).argmax())
    methods["ensemble3_vote"] = vote_map

    # 学生
    student = oof.copy()
    methods["fused9_student"] = seg_pred(student)

    # 旧 ONNX 单模型
    onnx_pred = None
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(os.path.join(RAW, "seednet_final.onnx"),
                                    providers=["CPUExecutionProvider"])
        xn = np.stack([csibench_norm(w) for w in X])
        xn = xn[:, None, :, :].transpose(0, 1, 3, 2).astype(np.float32)
        inp = sess.get_inputs()[0].name
        outs = []
        for i in range(0, len(xn), 128):
            o = sess.run(None, {inp: xn[i:i + 128]})[0]
            outs.append(o)
        onnx_prob = np.concatenate(outs)
        onnx_pred = onnx_prob.argmax(1)
        methods["prev_onnx"] = seg_pred(onnx_pred)
    except Exception as e:
        print("旧 ONNX 推理失败:", e)

    y_seg = [seg_true[s] for s in segs]
    out = {"protocol": {
        "teacher": "ensemble3 (A/B/C) probs9",
        "student": "seednet_final backbone (frozen) + new 9-class linear head",
        "loss": "0.5*CE + 0.5*T^2*KL, T=3",
        "splits": f"GroupKFold({args.folds}) by segment; segment-disjoint asserts",
        "data": "P1/P2 + P03 (9 classes), windows 200@100Hz",
        "epochs": args.epochs,
    }, "leak_checks": checks, "all_assertions_passed": all(
        c["assertion_passed"] for c in checks), "results": {}}

    for name, sp in methods.items():
        if sp is None:
            continue
        pred_seg = [sp[s] for s in segs]
        out["results"][name] = segment_metrics(y_seg, pred_seg)
        print(f"  {name:<16} 段级 acc={out['results'][name]['acc']*100:.1f}% "
              f"宏F1={out['results'][name]['macro_f1']:.3f} "
              f"跌倒 P/R/FPR={out['results'][name]['fall_precision']:.3f}/"
              f"{out['results'][name]['fall_recall']:.3f}/"
              f"{out['results'][name]['fall_fpr']:.3f}")

    # ---- 最终学生：全量训练 + 导出 pth/onnx ----
    head = distill_head(feat, y, p_teacher, np.ones(len(y), bool), cfg, seed=0)
    import seed_core
    base = seed_core.Watchman(PTH, use_ensemble=False)
    net = base.net
    with torch.no_grad():
        net.net.head_act.weight.copy_(head.weight.data)
        net.net.head_act.bias.copy_(head.bias.data)
    torch.save({"state": net.state_dict(), "arch": "seednet",
                "temperature": float(base.T), "win": WIN, "n_sub": N_SUB,
                "distilled_from": "ensemble3",
                "classes": CN9, "created": time.strftime("%Y-%m-%d %H:%M:%S")},
               FUSED_PTH)
    print("saved", FUSED_PTH)

    class Wrap(nn.Module):
        def __init__(self, n, T):
            super().__init__(); self.n = n; self.T = T
        def forward(self, x):
            o = self.n(x)
            return F.softmax(o["act"] / self.T, 1), o["embed"]
    net_cpu = net.cpu()
    wrap = Wrap(net_cpu, float(base.T)).eval()
    dummy = torch.randn(1, 1, N_SUB, WIN)
    torch.onnx.export(wrap, dummy, FUSED_ONNX, input_names=["csi"],
                      output_names=["act_prob", "embed"], opset_version=17,
                      dynamic_axes={"csi": {0: "batch"},
                                    "act_prob": {0: "batch"},
                                    "embed": {0: "batch"}} )
    print("saved", FUSED_ONNX, os.path.getsize(FUSED_ONNX), "bytes")

    # ONNX vs pth 对齐
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(FUSED_ONNX, providers=["CPUExecutionProvider"])
        probe = np.random.default_rng(7).normal(0.02, 0.005, (4, 1, N_SUB, WIN)).astype(np.float32)
        oo = sess.run(None, {"csi": probe})
        with torch.no_grad():
            tp, te = wrap(torch.from_numpy(probe))
        d_act = float(np.abs(oo[0] - tp.numpy()).max())
        d_emb = float(np.abs(oo[1] - te.numpy()).max())
        out["onnx_parity"] = {"act_max_abs_diff": d_act, "embed_max_abs_diff": d_emb,
                              "passed": d_act <= 1e-5 and d_emb <= 1e-5}
        print(f"ONNX parity: act={d_act:.2e} embed={d_emb:.2e} "
              f"passed={out['onnx_parity']['passed']}")
    except Exception as e:
        out["onnx_parity"] = {"error": str(e), "passed": False}

    # 达标判定
    vote = out["results"].get("ensemble3_vote")
    fused = out["results"].get("fused9_student")
    if vote and fused:
        out["decision"] = {
            "vote_acc": vote["acc"], "fused_acc": fused["acc"],
            "delta_pp": round((fused["acc"] - vote["acc"]) * 100, 2),
            "success": fused["acc"] >= vote["acc"] - 0.01,
            "rule": "fused 段级 acc ≥ 三模型投票 −1.0 点",
        }
    out["elapsed_s"] = round(time.time() - t0, 1)
    with open(EVAL, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("写入", EVAL)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
