# -*- coding: utf-8 -*-
r"""
clean_protocol.py —— 干净评估协议（修复"评估集与训练集不互斥"）

【为什么要这个脚本】
原训练脚本（run_super2.py / train_cnn.py / train_seednet.py）的切分是：
    va_idx = 从 P1 里抽 15%
    tr     = np.setdiff1d(arange(全部样本), va_idx)   <-- P2 / 3DO-d3 / WiFall 全在训练集里
但评估用的是【完整域】(i_p1 / i_p2 / i_d3)。
因此 P2 的 "67~69%"、3DO-d3 的 "91–95 点段" 是【训练集精度】，不是泛化精度。

本脚本用【同结构模型、同损失】，只把切分改成互斥：
    A 域内 5 折    —— 按【段】分组（同一 CSV 的所有窗口必须在同一折），P1 / P2 各自
    B 跨位置       —— 训练一个位置的全部段 → 测试另一个位置的全部段（双向）
    C 跨天         —— 3DO d1+d2 训练 → d3 测试
    D 多数类基线   —— 各测试集上的最朴素参照

【刻意不做的事】
· 不用 MAE 自监督预训练（会引入额外变量，且原脚本的 MAE 是在全量数据上做的）
· 不用 DANN 域对抗（同上）
这样四个协议完全同配方、可横向比较。绝对数值会低于历史配方，这是预期：
本脚本回答的是"协议一修，数字是多少"，不是"模型最强能到多少"。

【用法】
  python clean_protocol.py                  # 全部协议
  python clean_protocol.py --quick          # 只跑 B + C（最快看到真相）
  python clean_protocol.py --folds 5 --epochs 8 --seed 0
输出: raw/clean_protocol_results.json
"""
import os
import sys
import json
import time
import glob
import argparse

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from csi_io import load_csi_csv
from unified_dataset import (OUR_MAP, U2I, UNIFIED, UNIFIED_CN,
                             N_SUB, WIN, DS_OUR, load_3do,
                             csibench_norm, pad_subcarriers, to_windows)
from cnn_model import CSICNN

RAW = os.path.join(HERE, "raw")
OUT = os.path.join(RAW, "clean_protocol_results.json")
N_CLASS = len(UNIFIED)

# 与 run_super2 一致的粗类映射（运动=1 / 静止=0 / 跌倒风险=2）
COARSE = {U2I["empty"]: 0, U2I["walk"]: 1, U2I["run"]: 1, U2I["turn"]: 1,
          U2I["jump"]: 1, U2I["wave"]: 1, U2I["squat"]: 0,
          U2I["fall"]: 2, U2I["sit"]: 0}
COARSE_ARR = np.array([COARSE[i] for i in range(N_CLASS)], np.int64)
N_COARSE = 3


# ============================================================
# 数据加载（带【段 ID】，供按段分组）
# ============================================================
def load_ours_grouped(raw_dir=RAW):
    """返回 X[n,200,64] / y[n] / dom[n] (0=P1,1=P2) / seg[n] (每个 CSV 一个唯一 ID)"""
    X, y, dom, seg = [], [], [], []
    seg_id = 0
    bad = 0
    for sess, dom_id in (("p1", 0), ("p2", 1)):
        for tag, uni in OUR_MAP.items():
            files = sorted(glob.glob(os.path.join(raw_dir, f"{sess}_{tag}_*.csv")))
            for f in files:
                try:
                    ts, rssi, amp, ph = load_csi_csv(f)
                except Exception:
                    bad += 1
                    continue
                w = to_windows(amp, DS_OUR)
                if w is None:
                    bad += 1
                    continue
                w = pad_subcarriers(w)
                X.append(w)
                y.extend([U2I[uni]] * len(w))
                dom.extend([dom_id] * len(w))
                seg.extend([seg_id] * len(w))
                seg_id += 1
    X = np.concatenate(X).astype(np.float32)
    return X, np.array(y, np.int64), np.array(dom, np.int64), np.array(seg, np.int64), bad


# ============================================================
# 训练 / 评估
# ============================================================
def set_seed(s):
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
    # 可复现性（2026-11-15）：固定 cuDNN 算法，同种子逐位可复现。
    # 背景：未固定时 3DO 跨天协议同种子两次实测 41.19% / 38.65%（差 2.5 点），
    #      跨种子 37.83%~41.19%，单次结果不足以作为点估计对外引用。
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def make_x(X, idx, dev):
    """[n,200,64] -> [n,1,64,200] 功率归一化后的张量"""
    x = np.stack([csibench_norm(X[i]) for i in idx]).astype(np.float32)
    t = torch.from_numpy(x).permute(0, 2, 1).unsqueeze(1).contiguous()
    return t.to(dev)


def class_alphas(y, dev):
    cnt = np.bincount(y, minlength=N_CLASS).astype(np.float64)
    inv = 1.0 / np.maximum(cnt, 1.0)
    inv = inv / inv.mean()
    return torch.tensor(inv, dtype=torch.float32, device=dev)


def focal(logits, target, alpha=None, gamma=2.0):
    ce = F.cross_entropy(logits, target, reduction="none")
    pt = torch.exp(-ce)
    loss = (1.0 - pt) ** gamma * ce
    if alpha is not None:
        loss = alpha[target] * loss
    return loss.mean()


def evaluate(net, X, y, idx, dev, bs=128):
    net.eval()
    preds = []
    with torch.no_grad():
        for s in range(0, len(idx), bs):
            b = idx[s:s + bs]
            out = net(make_x(X, b, dev))
            preds.append(out["act"].argmax(1).cpu().numpy())
    pred = np.concatenate(preds)
    yt = y[idx]
    present = sorted(set(yt.tolist()))
    m = {
        "acc": float(accuracy_score(yt, pred)),
        "bal": float(balanced_accuracy_score(yt, pred)),
        "f1": float(f1_score(yt, pred, average="macro", labels=present,
                             zero_division=0)),
        "n": int(len(idx)),
    }
    # 跌倒类单独看
    fi = U2I["fall"]
    if fi in present:
        m["fall_f1"] = float(f1_score((yt == fi).astype(int),
                                      (pred == fi).astype(int),
                                      zero_division=0))
    return m, pred


def train_one(X, y, tr, dev, epochs=8, bs=32, lr=2e-3, seed=0, verbose=False):
    set_seed(seed)
    net = CSICNN(n_sub=N_SUB, window=WIN, n_class=N_CLASS, n_coarse=N_COARSE,
                 n_domain=12, use_domain_head=False, use_recon=True).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    alpha = class_alphas(y[tr], dev)
    rng = np.random.default_rng(seed)
    for ep in range(epochs):
        net.train()
        perm = rng.permutation(tr)
        tot, nb = 0.0, 0
        for s in range(0, len(perm), bs):
            b = perm[s:s + bs]
            if len(b) < 2:
                continue
            xb = make_x(X, b, dev)
            yb = torch.from_numpy(y[b]).to(dev)
            out = net(xb)
            loss = focal(out["act"], yb, alpha=alpha)
            loss = loss + 0.3 * F.cross_entropy(
                out["coarse"], torch.from_numpy(COARSE_ARR[y[b]]).to(dev))
            loss = loss + 0.1 * F.mse_loss(out["recon"], out["recon_target"])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.item())
            nb += 1
        sched.step()
        if verbose:
            print(f"      ep{ep + 1}/{epochs} loss={tot / max(nb, 1):.4f}")
    return net


def majority_baseline(y_tr, y_te):
    cnt = np.bincount(y_tr, minlength=N_CLASS)
    maj = int(cnt.argmax())
    return float((y_te == maj).mean())


# ============================================================
# 泄漏硬检查（2026-11-15 加固）
#    目的：把"我们没有泄漏"从声明变成可执行证据。
#    每一次成功断言都会追加一条 {name, kind, passed, n_train, n_test, overlap}
#    到 LEAK_CHECKS，最终写入 results.json 的 meta.leakage_checks。
#    失败即抛 AssertionError —— 切分一旦被改回去，脚本直接崩，不会产出数字。
# ============================================================
LEAK_CHECKS = []


def _record(name, kind, passed, n_train, n_test, overlap, record=True):
    rec = {"name": name, "kind": kind, "passed": bool(passed),
           "n_train": int(n_train), "n_test": int(n_test),
           "overlap": int(overlap)}
    if record:
        LEAK_CHECKS.append(rec)
    return rec


def assert_disjoint_indices(tr, te, name, record=True):
    """训练/测试索引必须互斥。显式 raise：即使 python -O 也不会被剥离。"""
    tr = np.asarray(tr, dtype=np.int64)
    te = np.asarray(te, dtype=np.int64)
    overlap = int(np.intersect1d(tr, te).size)
    if overlap != 0:
        raise AssertionError(
            f"[LEAKAGE] {name}: 训练/测试索引重叠 {overlap} 个窗口")
    assert len(np.intersect1d(tr, te)) == 0, \
        f"[LEAKAGE] {name}: 训练/测试索引重叠 {overlap} 个窗口"
    return _record(name, "index_disjoint", True, tr.size, te.size, overlap,
                   record=record)


def assert_no_segment_crossing(tr, te, seg, name, record=True):
    """按段分组：训练段集合与测试段集合必须无交集（同一 CSV 的窗口不得跨折）。"""
    tr = np.asarray(tr, dtype=np.int64)
    te = np.asarray(te, dtype=np.int64)
    seg = np.asarray(seg, dtype=np.int64)
    common = set(seg[tr].tolist()) & set(seg[te].tolist())
    overlap = len(common)
    if overlap:
        raise AssertionError(
            f"[LEAKAGE] {name}: {overlap} 个 CSV 段同时出现在训练与测试"
            f"（例：{sorted(common)[:5]}）")
    assert len(set(seg[tr].tolist()) & set(seg[te].tolist())) == 0, \
        f"[LEAKAGE] {name}: {overlap} 个 CSV 段跨折"
    return _record(name, "segment_disjoint", True, tr.size, te.size, overlap,
                   record=record)


def assert_no_domain_overlap(dom, tr, te, name, record=True):
    """协议 C：训练域与测试域（3DO 的 day id）必须无交集。"""
    tr = np.asarray(tr, dtype=np.int64)
    te = np.asarray(te, dtype=np.int64)
    dom = np.asarray(dom, dtype=np.int64)
    common = set(dom[tr].tolist()) & set(dom[te].tolist())
    overlap = len(common)
    if overlap:
        raise AssertionError(
            f"[LEAKAGE] {name}: 训练域与测试域重叠 {sorted(common)}（跨天协议不允许）")
    assert len(set(dom[tr].tolist()) & set(dom[te].tolist())) == 0, \
        f"[LEAKAGE] {name}: 训练/测试域重叠 {sorted(common)}"
    return _record(name, "domain_disjoint", True, tr.size, te.size, overlap,
                   record=record)


def audit_selfcheck():
    """故意构造 3 种泄漏切分，确认断言会抛错（阴性/阳性对照都做）。

    返回 meta.audit_selfcheck：
        passed=True  表示三种注入泄漏全部被捕获，且合法切分未被误报。
    """
    cases = {}

    # 对照：合法互斥切分不应抛错
    ok_tr = np.arange(0, 50)
    ok_te = np.arange(50, 100)
    assert_disjoint_indices(ok_tr, ok_te, "selfcheck/control_disjoint",
                            record=False)
    cases["control_disjoint_not_raised"] = True

    # 注入 1：索引泄漏（tr/te 共享 10 个窗口）
    leak_tr = np.arange(0, 60)
    leak_te = np.arange(50, 100)
    try:
        assert_disjoint_indices(leak_tr, leak_te,
                                "selfcheck/injected_index_leak", record=False)
        cases["injected_index_leak"] = {"passed": False, "detail": "未抛错"}
    except AssertionError as e:
        cases["injected_index_leak"] = {"passed": True, "detail": str(e)}

    # 注入 2：按段分组泄漏（同一段同时出现在 tr / te）
    seg = np.arange(100) // 10                     # 段 0..9
    s_tr = np.arange(0, 55)                        # 含段 5
    s_te = np.arange(50, 100)                      # 也含段 5
    try:
        assert_no_segment_crossing(s_tr, s_te, seg,
                                   "selfcheck/injected_segment_leak",
                                   record=False)
        cases["injected_segment_leak"] = {"passed": False, "detail": "未抛错"}
    except AssertionError as e:
        cases["injected_segment_leak"] = {"passed": True, "detail": str(e)}

    # 注入 3：协议 C 训练/测试域重叠（day 3 同时出现在两边）
    dom = np.array([2] * 50 + [3] * 50, dtype=np.int64)
    try:
        assert_no_domain_overlap(dom, np.arange(0, 100), np.arange(50, 100),
                                 "selfcheck/injected_domain_leak", record=False)
        cases["injected_domain_leak"] = {"passed": False, "detail": "未抛错"}
    except AssertionError as e:
        cases["injected_domain_leak"] = {"passed": True, "detail": str(e)}

    passed = (cases["control_disjoint_not_raised"]
              and cases["injected_index_leak"]["passed"]
              and cases["injected_segment_leak"]["passed"]
              and cases["injected_domain_leak"]["passed"])
    return {"name": "audit_selfcheck", "passed": bool(passed),
            "detail": "注入 3 类泄漏切分，断言全部抛错=修复生效；"
                      "合法切分无误报",
            "cases": cases}


# ============================================================
# 协议
# ============================================================
def protocol_A(X, y, dom, seg, dev, folds, epochs, seed, tag_):
    """域内 5 折，按【段】分组"""
    res = {}
    for dom_id, name in ((0, "P1"), (1, "P2")):
        idx = np.where(dom == dom_id)[0]
        segs = np.unique(seg[idx])
        rng = np.random.default_rng(0)
        u = segs.copy()
        rng.shuffle(u)
        fold_of = {int(s): i % folds for i, s in enumerate(u)}
        fid = np.array([fold_of[int(s)] for s in seg[idx]])
        accs, bals, f1s, fall, majs = [], [], [], [], []
        for k in range(folds):
            te = idx[fid == k]
            tr = idx[fid != k]
            # ---- 泄漏硬检查（失败即崩，不产出数字） ----
            assert_disjoint_indices(tr, te, f"A/{name}/fold{k + 1}")
            assert_no_segment_crossing(tr, te, seg, f"A/{name}/fold{k + 1}")
            majs.append(majority_baseline(y[tr], y[te]))
            net = train_one(X, y, tr, dev, epochs=epochs, seed=seed)
            m, _ = evaluate(net, X, y, te, dev)
            accs.append(m["acc"]); bals.append(m["bal"]); f1s.append(m["f1"])
            if "fall_f1" in m:
                fall.append(m["fall_f1"])
            print(f"  [A/{name}] fold{k + 1} acc={m['acc'] * 100:.1f}%  "
                  f"bal={m['bal'] * 100:.1f}%  f1={m['f1']:.3f}  n={m['n']}")
        res[name] = {
            "protocol": f"域内 {folds} 折（按段分组）",
            "acc_mean": float(np.mean(accs)), "acc_std": float(np.std(accs)),
            "bal_mean": float(np.mean(bals)), "f1_mean": float(np.mean(f1s)),
            "fall_f1_mean": float(np.mean(fall)) if fall else None,
            "folds": [round(a, 4) for a in accs],
            "n_windows": int(len(idx)),
            "n_segments": int(len(segs)),
            "majority_baseline": float(np.mean(majs)),
            "note": f"标签 {tag_}",
        }
    return res


def protocol_B(X, y, dom, seg, dev, epochs, seed):
    """跨位置：训练一个位置全部段 → 测试另一个位置全部段"""
    res = {}
    for src, dst, name in ((0, 1, "P1→P2"), (1, 0, "P2→P1")):
        tr = np.where(dom == src)[0]
        te = np.where(dom == dst)[0]
        # ---- 泄漏硬检查（失败即崩，不产出数字） ----
        assert_disjoint_indices(tr, te, f"B/{name}")
        assert_no_segment_crossing(tr, te, seg, f"B/{name}")
        net = train_one(X, y, tr, dev, epochs=epochs, seed=seed)
        m, pred = evaluate(net, X, y, te, dev)
        maj = majority_baseline(y[tr], y[te])
        res[name] = {**m, "protocol": "训练源位置全部段 → 测试目标位置全部段",
                     "train_n": int(len(tr)), "majority_baseline": maj,
                     "below_majority": bool(m["acc"] < maj)}
        print(f"  [B/{name}] acc={m['acc'] * 100:.1f}%  bal={m['bal'] * 100:.1f}%  "
              f"f1={m['f1']:.3f}  (多数类基线 {maj * 100:.1f}%)")
    return res


def protocol_C(dev, epochs, seed):
    """跨天：3DO d1+d2 训练 → d3 测试"""
    Xt, yt, dt, _ = load_3do()
    if len(yt) == 0:
        return {"skipped": "3DO 缓存缺失或为空"}
    tr = np.where((dt == 2) | (dt == 3))[0]
    te = np.where(dt == 4)[0]
    # ---- 泄漏硬检查（失败即崩，不产出数字） ----
    assert_disjoint_indices(tr, te, "C/3DO-d1+d2→d3")
    assert_no_domain_overlap(dt, tr, te, "C/3DO-d1+d2→d3")
    present_tr = sorted(set(yt[tr].tolist()))
    present_te = sorted(set(yt[te].tolist()))
    net = train_one(Xt, yt, tr, dev, epochs=epochs, seed=seed)
    m, _ = evaluate(net, Xt, yt, te, dev)
    maj = majority_baseline(yt[tr], yt[te])
    print(f"  [C/3DO d1+d2→d3] acc={m['acc'] * 100:.1f}%  bal={m['bal'] * 100:.1f}%  "
          f"f1={m['f1']:.3f}  (多数类基线 {maj * 100:.1f}%)")
    return {
        "3DO d1+d2 → d3": {**m, "protocol": "训练 d1+d2 全部窗口 → 测试 d3 全部窗口",
                           "train_n": int(len(tr)), "test_n": int(len(te)),
                           "majority_baseline": maj,
                           "classes_train": [UNIFIED_CN[i] for i in present_tr],
                           "classes_test": [UNIFIED_CN[i] for i in present_te],
                           "caveat": "同一样本的 2 个窗口未按样本分组，存在轻度组内相关性"},
    }


def run_c_multiseed(dev, epochs, seeds):
    """协议 C 多 seed：返回 acc_mean/acc_std/per_seed + history（旧单次值已撤回）。"""
    per_seed, extras = [], None
    for sd in seeds:
        r = protocol_C(dev, epochs, sd)["3DO d1+d2 → d3"]
        extras = r
        per_seed.append({"seed": int(sd),
                         "acc": float(r["acc"]), "bal": float(r["bal"]),
                         "f1": float(r["f1"]),
                         "fall_f1": float(r["fall_f1"])})
    import numpy as _np
    acc = _np.array([x["acc"] for x in per_seed], dtype=float)
    bal = _np.array([x["bal"] for x in per_seed], dtype=float)
    f1 = _np.array([x["f1"] for x in per_seed], dtype=float)
    ff = _np.array([x["fall_f1"] for x in per_seed], dtype=float)
    ddof = 1 if len(per_seed) > 1 else 0
    print("\n[C 汇总] " + "  ".join("seed%d=%.2f%%" % (x["seed"], x["acc"] * 100)
                                     for x in per_seed)
          + "   →  %.2f%% ± %.2f%%（n=%d）"
          % (acc.mean() * 100, acc.std(ddof=ddof) * 100, len(per_seed)))
    return {
        "dataset": "3DO d1+d2 → d3",
        "protocol": "训练 d1+d2 全部窗口 → 测试 d3 全部窗口（三类映射 b/l/s）",
        "n_seeds": len(seeds),
        "seeds": [int(x) for x in seeds],
        "acc_mean": float(acc.mean()),
        "acc_std": float(acc.std(ddof=ddof)),
        "bal_mean": float(bal.mean()),
        "bal_std": float(bal.std(ddof=ddof)),
        "f1_mean": float(f1.mean()),
        "fall_f1_mean": float(ff.mean()),
        "fall_f1_std": float(ff.std(ddof=ddof)),
        "per_seed": per_seed,
        "n": extras.get("n"),
        "train_n": extras.get("train_n"),
        "test_n": extras.get("test_n"),
        "majority_baseline": extras.get("majority_baseline"),
        "classes_train": extras.get("classes_train"),
        "classes_test": extras.get("classes_test"),
        "caveat": extras.get("caveat"),
        "history": {
            "superseded": True,
            "single_run_2026-11-14_acc": 0.41099,
            "single_run_2026-11-14_note": "非确定性单次运行；同 seed 复跑 41.19/38.65，"
                                          "不可复现，已撤回",
        },
        "note": "固定 cuDNN deterministic（cudnn.deterministic=True, benchmark=False）；"
                "同种子逐位可复现",
    }


# ============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true", help="只跑 B + C")
    ap.add_argument("--seeds", type=int, nargs="+", default=None,
                    help="协议 C 的多随机种子，如 --seeds 0 17 42（默认用 --seed）")
    ap.add_argument("--protocol", choices=["all", "A", "B", "C"], default="all",
                    help="只跑指定协议（部分运行时保留其余协议的旧结果）")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    dev = args.device
    t0 = time.time()
    print("=" * 78)
    print("clean_protocol —— 干净评估协议（互斥切分）")
    print("=" * 78)
    print(f"设备 {dev}   轮数 {args.epochs}   种子 {args.seed}")

    X, y, dom, seg, bad = load_ours_grouped()
    print(f"自采 {X.shape}  类 {len(set(y.tolist()))}  "
          f"P1 {int((dom == 0).sum())} 窗 / P2 {int((dom == 1).sum())} 窗  "
          f"段数 {len(np.unique(seg))}  坏文件 {bad}")
    if bad:
        print(f"  ⚠ {bad} 个 CSV 被跳过（详见 csi_io.load_csi_csv）")

    out = {"meta": {"time": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "device": dev, "epochs": args.epochs, "seed": args.seed,
                    "folds": args.folds,
                    "note": "同模型同损失，仅切分互斥；不用 MAE/DANN",
                    "deterministic": True,
                    "determinism_note": "cudnn.deterministic=True/benchmark=False；"
                                        "同种子逐位可复现（未固定时 3DO 跨天同种子两次差 2.5 点）"}}

    # ---- 断言自测（先跑：证明"故意泄漏会被抓"）----
    sc = audit_selfcheck()
    out["meta"]["audit_selfcheck"] = sc
    print(f"\n[自测] 故意注入泄漏切分 → 断言捕获 = {sc['passed']} "
          f"(index/segment/domain 三项均须抛错)")
    if not sc["passed"]:
        raise SystemExit("[FATAL] 泄漏自测未通过：断言没有起作用")

    seeds = args.seeds if args.seeds else [args.seed]
    old = {}
    if os.path.exists(OUT):
        try:
            old = json.load(open(OUT, encoding="utf-8"))
        except Exception:
            old = {}

    run_a = (args.protocol in ("all", "A")) and (not args.quick)
    run_b = args.protocol in ("all", "B")
    run_c = args.protocol in ("all", "C")

    if run_a:
        print("\n[协议 A] 域内 5 折（按段分组）")
        out["A_in_domain"] = protocol_A(X, y, dom, seg, dev, args.folds,
                                        args.epochs, args.seed, "自采 CSV")
    else:
        out["A_in_domain"] = old.get("A_in_domain", {"skipped": "--quick"})

    if run_b:
        print("\n[协议 B] 跨位置（训练一个位置 → 测试另一个位置）")
        out["B_cross_position"] = protocol_B(X, y, dom, seg, dev, args.epochs,
                                             args.seed)
    else:
        out["B_cross_position"] = old.get("B_cross_position", {})

    if run_c:
        print("\n[协议 C] 跨天（3DO d1+d2 → d3），seeds=%s" % seeds)
        out["C_cross_day"] = run_c_multiseed(dev, args.epochs, seeds)
    else:
        out["C_cross_day"] = old.get("C_cross_day", {})

    out["meta"]["elapsed_min"] = round((time.time() - t0) / 60, 1)

    # ---- 泄漏断言清单落盘 ----
    n_idx = sum(1 for c in LEAK_CHECKS if c["kind"] == "index_disjoint")
    n_seg = sum(1 for c in LEAK_CHECKS if c["kind"] == "segment_disjoint")
    n_dom = sum(1 for c in LEAK_CHECKS if c["kind"] == "domain_disjoint")
    out["meta"]["leakage_checks"] = LEAK_CHECKS
    # 门禁/外部工具读取的顶层别名（与 meta 同源，便于 adapt_compare 等对齐）
    out["leak_checks"] = LEAK_CHECKS
    out["all_assertions_passed"] = bool(LEAK_CHECKS) and all(
        c["passed"] for c in LEAK_CHECKS)
    out["meta"]["leakage_summary"] = {
        "n_checks": len(LEAK_CHECKS),
        "n_passed": sum(1 for c in LEAK_CHECKS if c["passed"]),
        "all_passed": all(c["passed"] for c in LEAK_CHECKS),
        "breakdown": {"index_disjoint": n_idx,
                      "segment_disjoint": n_seg,
                      "domain_disjoint": n_dom},
        "meaning": "训练/测试索引互斥 + 按段分组无跨折 + 跨天协议训练/测试域无交集",
    }
    print("\n[泄漏断言] %d 条：index=%d / segment=%d / domain=%d，全部 passed=%s"
          % (len(LEAK_CHECKS), n_idx, n_seg, n_dom,
             out["meta"]["leakage_summary"]["all_passed"]))
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("\n" + "=" * 78)
    print(f"结果已写入 {OUT}   用时 {out['meta']['elapsed_min']} 分钟")
    print("=" * 78)


if __name__ == "__main__":
    main()
