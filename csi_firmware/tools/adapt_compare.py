# -*- coding: utf-8 -*-
r"""adapt_compare.py —— 少样本适配方法横向对比（P1→P2 跨位置）

【协议】
  基座：CSICNN（与 clean_protocol / cnn_v3 同构），**只用 P1 的 270 段训练**。
        说明：raw/cnn_v3.pth 与 seednet_final.pth 的训练集包含 P2（Stage-1 全数据），
        直接拿来当跨位置基座会把目标域泄漏进基座；故本脚本从零训练 P1-only 基座，
        并缓存到 raw/base_p1_only.pth 供复跑。
  目标域：P2 的 270 段，按【段】划成 适配集 / 测试集：
        每类取 K 段进适配集（若该类段数不足则留 5 段给测试集，K 自动封顶），
        其余段全部进测试集。断言：适配段 ∩ 测试段 = ∅（结果 JSON 记录）。
  方法（同一基座、同一划分、同一超参）：
        A 零样本         无任何适配
        B BN 统计适应    所有 BN 切 train，前向适配集更新 running stats（无梯度）
        C 全量微调       lr 3e-4, 5 epoch, 全部参数
        D LoRA/低秩适配   冻结主体，只训 feat→feat+α·feat·A·B（rank 8, 1,280 参数）
        E 线性探针       冻结骨干，只重训分类头（80×9=729 参数）
        F 类质心重校准    无梯度，用适配集重算 80 维特征质心，最近类心分类
  种子：0 / 17 / 42（控制 P2 适配段抽样与适配训练随机性；基座固定 seed 0）。
  指标：accuracy / balanced accuracy / macro-F1 / fall-F1（均在同一测试集上）。

输出：
  raw/base_p1_only.pth（基座缓存）
  raw/adapt_compare_results.json
  figures/fig9_adapt_compare.png
  figures/tab_adapt_compare.md
"""
import argparse
import copy
import json
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

import clean_protocol as CP
from cnn_model import CSICNN
from seednet_model import RoomLoRA

RAW = os.path.join(HERE, "raw")
FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "figures")
BASE_CK = os.path.join(RAW, "base_p1_only.pth")
OUT_JSON = os.path.join(RAW, "adapt_compare_results.json")
OUT_FIG = os.path.join(FIG, "fig9_adapt_compare.png")
OUT_TAB = os.path.join(FIG, "tab_adapt_compare.md")

BASE_EPOCHS = 8
BASE_LR = 2e-3
FT_LR = 3e-4          # C 全量微调（协议指定）
ADAPT_EPOCHS = 5      # C/D/E 共用
ADAPT_LR = 1e-3       # D/E（适配器/头）；C 用 FT_LR
LORA_RANK = 8
BS = 32
FALL = CP.U2I["fall"]


# ============================================================
# 数据
# ============================================================
def load_data():
    X, y, dom, seg, bad = CP.load_ours_grouped()
    p1 = np.where(dom == 0)[0]
    p2 = np.where(dom == 1)[0]
    print("[data] windows total=%d bad=%d  P1=%d  P2=%d  P2 segments=%d"
          % (len(X), bad, len(p1), len(p2), len(np.unique(seg[p2]))))
    return X, y, seg, p1, p2


# ============================================================
# 基座（P1-only）
# ============================================================
def build_base(X, y, p1, dev):
    if os.path.exists(BASE_CK):
        ck = torch.load(BASE_CK, map_location="cpu", weights_only=False)
        net = CSICNN(n_sub=64, window=200, n_class=CP.N_CLASS, n_coarse=CP.N_COARSE,
                     n_domain=12, use_domain_head=False, use_recon=True)
        net.load_state_dict(ck["state"])
        net.to(dev).eval()
        print("[base] loaded cache  (P1 windows=%d, seed=%s)" % (len(p1), ck.get("seed")))
        return net, ck.get("train_info", {})
    print("[base] training P1-only CSICNN (%d epochs, lr=%g)..." % (BASE_EPOCHS, BASE_LR))
    t0 = time.time()
    net = CP.train_one(X, y, p1, dev, epochs=BASE_EPOCHS, bs=BS, lr=BASE_LR, seed=0)
    net.eval()
    m, _ = CP.evaluate(net, X, y, p1, dev)
    info = dict(p1_train=m, epochs=BASE_EPOCHS, lr=BASE_LR, windows=int(len(p1)))
    torch.save({"state": net.state_dict(), "seed": 0, "train_info": info}, BASE_CK)
    print("[base] P1 in-domain acc=%.3f  (%.0fs) -> %s"
          % (m["acc"], time.time() - t0, BASE_CK))
    return net, info


# ============================================================
# P2 划分
# ============================================================
def split_target(y, seg, p2, K, seed):
    """每类取 K 段进适配集，其余段进测试集（按段互斥）。"""
    rng = np.random.default_rng(seed)
    adapt_segs, test_segs = [], []
    per_class = {}
    for c in sorted(set(y[p2].tolist())):
        s_c = np.unique(seg[p2][y[p2] == c])
        rng.shuffle(s_c)
        n = len(s_c)
        k = min(K, max(0, n - 5))          # 至少留 5 段给测试集
        adapt_segs += list(s_c[:k])
        test_segs += list(s_c[k:])
        per_class[int(c)] = dict(n_seg=int(n), adapt=int(k), test=int(n - k))
    adapt_segs = set(int(s) for s in adapt_segs)
    test_segs = set(int(s) for s in test_segs)
    # —— 泄漏断言 ——
    assert adapt_segs.isdisjoint(test_segs), "adapt/test segment overlap!"
    a_idx = p2[np.array([int(s) in adapt_segs for s in seg[p2]])]
    t_idx = p2[np.array([int(s) in test_segs for s in seg[p2]])]
    a_win_segs = set(int(s) for s in seg[a_idx])
    t_win_segs = set(int(s) for s in seg[t_idx])
    assert a_win_segs.isdisjoint(t_win_segs), "adapt/test window-level overlap!"
    assert len(a_idx) + len(t_idx) == len(p2)
    return a_idx, t_idx, dict(adapt_segments=len(adapt_segs), test_segments=len(test_segs),
                              adapt_windows=int(len(a_idx)), test_windows=int(len(t_idx)),
                              per_class=per_class,
                              adapt_test_segment_overlap=0, adapt_test_window_overlap=0,
                              assertion_passed=True)


# ============================================================
# 工具
# ============================================================
def evaluate(net, X, y, idx, dev, room=None, bs=128):
    net.eval()
    P, Y = [], []
    with torch.no_grad():
        for s in range(0, len(idx), bs):
            b = idx[s:s + bs]
            xb = CP.make_x(X, b, dev)
            out = net(xb) if room is None else net(xb, room=room)
            P.append(torch.softmax(out["act"], 1).cpu().numpy())
            Y.append(y[b])
    P, Y = np.concatenate(P), np.concatenate(Y)
    pred = P.argmax(1)
    present = sorted(set(Y.tolist()))
    return dict(acc=float(accuracy_score(Y, pred)),
                bal=float(balanced_accuracy_score(Y, pred)),
                f1=float(f1_score(Y, pred, average="macro", labels=present,
                                  zero_division=0)),
                fall_f1=float(f1_score((Y == FALL).astype(int),
                                       (pred == FALL).astype(int), zero_division=0)),
                n=int(len(Y)))


def features(net, X, idx, dev, bs=128):
    net.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(idx), bs):
            b = idx[s:s + bs]
            out.append(net(CP.make_x(X, b, dev))["feat"].cpu().numpy())
    return np.concatenate(out)


def freeze_all(net):
    for p in net.parameters():
        p.requires_grad = False


def head_train(net, X, y, fit_idx, dev, epochs=ADAPT_EPOCHS, lr=ADAPT_LR, seed=0):
    """只训练 head_act（线性探针）。"""
    CP.set_seed(seed)
    net = copy.deepcopy(net).to(dev)
    freeze_all(net)
    feat_dim = net.head_act.in_features
    net.head_act = torch.nn.Linear(feat_dim, CP.N_CLASS).to(dev)
    opt = torch.optim.AdamW(net.head_act.parameters(), lr=lr, weight_decay=1e-2)
    rng = np.random.default_rng(seed)
    for ep in range(epochs):
        net.eval()          # 冻结主体：BN 用 running stats
        perm = rng.permutation(fit_idx)
        for s in range(0, len(perm), BS):
            b = perm[s:s + BS]
            if len(b) < 2:
                continue
            xb = CP.make_x(X, b, dev)
            yb = torch.from_numpy(y[b]).to(dev)
            with torch.no_grad():
                h = net(xb)["feat"].detach()
            logits = net.head_act(h)
            loss = CP.focal(logits, yb, alpha=CP.class_alphas(y[fit_idx], dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    return net


def finetune(net, X, y, fit_idx, dev, epochs=ADAPT_EPOCHS, lr=FT_LR, seed=0, lora=False):
    CP.set_seed(seed)
    net = copy.deepcopy(net).to(dev)
    if lora:
        freeze_all(net)
        net.lora = RoomLoRA(d=80, r=LORA_RANK, rooms=1, alpha=2.0).to(dev)
        for p in net.lora.parameters():
            p.requires_grad = True
        params = list(net.lora.parameters())
    else:
        for p in net.parameters():
            p.requires_grad = True
        params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=(ADAPT_LR if lora else lr), weight_decay=1e-2)
    alpha = CP.class_alphas(y[fit_idx], dev)
    rng = np.random.default_rng(seed)
    for ep in range(epochs):
        net.train() if not lora else net.eval()
        if lora:
            # 主体保持 eval（BN 冻结），仅 LoRA 参与训练
            for m in net.modules():
                if isinstance(m, torch.nn.BatchNorm2d):
                    m.eval()
        perm = rng.permutation(fit_idx)
        for s in range(0, len(perm), BS):
            b = perm[s:s + BS]
            if len(b) < 2:
                continue
            xb = CP.make_x(X, b, dev)
            yb = torch.from_numpy(y[b]).to(dev)
            out = net(xb, room=0) if lora else net(xb)
            loss = CP.focal(out["act"], yb, alpha=alpha)
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    return net


def bn_adapt(net, X, fit_idx, dev, bs=128):
    """BN 统计适应：所有 BN 切 train，前向适配集（无梯度），不训练任何参数。"""
    net = copy.deepcopy(net).to(dev)
    for m in net.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.train()
            m.momentum = 0.1
    with torch.no_grad():
        perm = np.random.default_rng(0).permutation(fit_idx)
        for s in range(0, len(perm), bs):
            b = perm[s:s + bs]
            net(CP.make_x(X, b, dev))
    net.eval()
    return net


def centroid_eval(net, X, y, fit_idx, test_idx, dev):
    """无梯度：用适配集特征算类质心，最近质心分类。"""
    Ftr = features(net, X, fit_idx, dev)
    ytr = y[fit_idx]
    C, labels = [], []
    for c in sorted(set(ytr.tolist())):
        C.append(Ftr[ytr == c].mean(0))
        labels.append(c)
    C = np.stack(C)
    Fte = features(net, X, test_idx, dev)
    d = ((Fte[:, None, :] - C[None, :, :]) ** 2).sum(-1)
    pred = np.array(labels)[d.argmin(1)]
    Y = y[test_idx]
    present = sorted(set(Y.tolist()))
    return dict(acc=float(accuracy_score(Y, pred)),
                bal=float(balanced_accuracy_score(Y, pred)),
                f1=float(f1_score(Y, pred, average="macro", labels=present,
                                  zero_division=0)),
                fall_f1=float(f1_score((Y == FALL).astype(int),
                                       (pred == FALL).astype(int), zero_division=0)),
                n=int(len(Y)))


# ============================================================
# 主流程
# ============================================================
METHODS = ["A", "B", "C", "D", "E", "F"]
MNAME = {"A": "Zero-shot (no adaptation)", "B": "BN statistics adaptation",
         "C": "Full fine-tune", "D": "LoRA (rank-8, 1,280 params)",
         "E": "Linear probe (head only)", "F": "Class-centroid recalibration"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, nargs="+", default=[5, 10, 20, 50])
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 17, 42])
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("[dev]", dev)
    X, y, seg, p1, p2 = load_data()
    base, base_info = build_base(X, y, p1, dev)

    # P1 自检（基座可训练性）
    p1m, _ = CP.evaluate(base, X, y, p1, dev)
    print("[base] P1 in-domain acc=%.3f bal=%.3f" % (p1m["acc"], p1m["bal"]))

    results = []
    leak_checks = []
    t0 = time.time()
    for K in args.k:
        for seed in args.seeds:
            a_idx, t_idx, split = split_target(y, seg, p2, K, seed)
            leak_checks.append(dict(K=K, seed=seed, **split))
            print("\n[K=%d seed=%d] adapt_seg=%d test_seg=%d adapt_win=%d test_win=%d"
                  % (K, seed, split["adapt_segments"], split["test_segments"],
                     split["adapt_windows"], split["test_windows"]))
            for meth in args.methods:
                ts = time.time()
                if meth == "A":
                    m = evaluate(base, X, y, t_idx, dev)
                elif meth == "B":
                    nb = bn_adapt(base, X, a_idx, dev)
                    m = evaluate(nb, X, y, t_idx, dev)
                elif meth == "C":
                    nb = finetune(base, X, y, a_idx, dev, lr=FT_LR, seed=seed)
                    m = evaluate(nb, X, y, t_idx, dev)
                elif meth == "D":
                    nb = finetune(base, X, y, a_idx, dev, seed=seed, lora=True)
                    m = evaluate(nb, X, y, t_idx, dev, room=0)
                elif meth == "E":
                    nb = head_train(base, X, y, a_idx, dev, seed=seed)
                    m = evaluate(nb, X, y, t_idx, dev)
                elif meth == "F":
                    m = centroid_eval(base, X, y, a_idx, t_idx, dev)
                else:
                    raise SystemExit("unknown method " + meth)
                results.append(dict(K=K, seed=seed, method=meth, **m,
                                    seconds=round(time.time() - ts, 2)))
                print("   %s %-30s acc=%.3f bal=%.3f fallF1=%.3f  (%.1fs)"
                      % (meth, MNAME[meth], m["acc"], m["bal"], m["fall_f1"],
                         time.time() - ts))

    # ---------------- 汇总 ----------------
    agg = []
    for K in args.k:
        for meth in args.methods:
            rs = [r for r in results if r["K"] == K and r["method"] == meth]
            if not rs:
                continue
            row = dict(K=K, method=meth, name=MNAME[meth], n_seeds=len(rs))
            for mkey in ("acc", "bal", "f1", "fall_f1"):
                v = [r[mkey] for r in rs]
                row[mkey] = float(np.mean(v))
                row[mkey + "_std"] = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
                row[mkey + "_by_seed"] = [round(float(x), 4) for x in v]
            agg.append(row)

    env = dict(python=sys.version.split()[0], torch=torch.__version__,
               cuda=torch.cuda.is_available(),
               gpu=(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"),
               base="CSICNN P1-only, %d epochs, lr=%g, seed=0" % (BASE_EPOCHS, BASE_LR),
               ft_lr=FT_LR, adapt_epochs=ADAPT_EPOCHS, adapt_lr=ADAPT_LR,
               lora_rank=LORA_RANK, batch=BS,
               base_p1_indomain=p1m,
               note="raw/cnn_v3.pth 与 seednet_final.pth 的训练集含 P2（Stage-1 全数据），"
                    "直接用作跨位置基座会把目标域泄漏进基座；故基座按 P1-only 从零训练。")

    out = dict(protocol=dict(source="P1 -> P2, segment-grouped",
                             base_model="CSICNN (clean_protocol 同构)",
                             adapt_split="per-class K segments; rest -> test; assert disjoint",
                             metrics=["acc", "bal", "f1", "fall_f1"],
                             seeds=args.seeds, k_list=args.k, methods=args.methods),
               environment=env,
               leak_checks=leak_checks,
               all_assertions_passed=bool(all(l["assertion_passed"] for l in leak_checks)),
               per_run=results, summary=agg,
               elapsed_s=round(time.time() - t0, 1))
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("\n[json]", OUT_JSON)
    make_fig(out)
    make_table(out)
    return out


def make_fig(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
        "ytick.labelsize": 7, "legend.fontsize": 5.6,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "savefig.dpi": 300, "axes.spines.top": False, "axes.spines.right": False})
    ks = out["protocol"]["k_list"]
    colors = {"A": "#555b61", "B": "#b03a2e", "C": "#8e6c3a",
              "D": "#2f5d8a", "E": "#3d8b6d", "F": "#7a4f9a"}
    markers = {"A": "o", "B": "v", "C": "^", "D": "s", "E": "D", "F": "P"}
    styles = {"A": (0, (1, 1)), "B": "-", "C": "-", "D": "-", "E": "-", "F": "-"}

    fig, ax = plt.subplots(figsize=(3.4, 2.75))
    # 零样本水平线
    zs = [r for r in out["summary"] if r["method"] == "A"]
    if zs:
        z = float(np.mean([r["acc"] for r in zs]))
        ax.axhline(z, color=colors["A"], lw=0.7, ls=styles["A"], label="Zero-shot level (%.3f)" % z)
    for meth in out["protocol"]["methods"]:
        xs, ys, es = [], [], []
        for K in ks:
            r = next((s for s in out["summary"] if s["K"] == K and s["method"] == meth), None)
            if not r:
                continue
            xs.append(K)
            ys.append(r["acc"])
            es.append(r["acc_std"])
        if not xs:
            continue
        ax.errorbar(xs, ys, yerr=es, marker=markers[meth], ms=3.6, lw=0.9,
                    capsize=1.8, elinewidth=0.6, color=colors[meth],
                    label="%s %s" % (meth, MNAME[meth].split(" (")[0]))
    ax.set_xscale("log")
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("adaptation segments per class (K)")
    ax.set_ylabel("P2 test accuracy")
    ax.grid(lw=0.3, color="#e3e3e3", axis="y")
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=False, ncol=1, handlelength=1.6)
    ntest = out["leak_checks"][0]["test_windows"] if out["leak_checks"] else 0
    ax.text(0.02, 0.98, "P1 -> P2, segment-grouped; seeds 0/17/42; mean ± s.d.",
            transform=ax.transAxes, ha="left", va="top", fontsize=5.6, color="#555b61")
    fig.tight_layout(pad=0.25)
    fig.savefig(OUT_FIG, dpi=300, facecolor="white")
    plt.close(fig)
    print("[fig]", OUT_FIG)


def make_table(out):
    ks = out["protocol"]["k_list"]
    L = []
    L.append("| Method | " + " | ".join("K=%d acc / bal / fall-F1" % k for k in ks) + " |")
    L.append("|---" + "|---" * len(ks) + "|")
    for meth in out["protocol"]["methods"]:
        cells = []
        for K in ks:
            r = next((s for s in out["summary"] if s["K"] == K and s["method"] == meth), None)
            cells.append("—" if not r else "%.3f±%.3f / %.3f±%.3f / %.3f±%.3f"
                         % (r["acc"], r["acc_std"], r["bal"], r["bal_std"],
                            r["fall_f1"], r["fall_f1_std"]))
        L.append("| %s | %s |" % (MNAME[meth], " | ".join(cells)))
    L.append("")
    L.append("*P1→P2 cross-position, segment-grouped; P2 adapted with K segments/class, "
             "rest held out; 3 seeds (0/17/42), mean ± s.d.; base = CSICNN trained on P1 only.*")
    L.append("")
    L.append("**Leak check**: 适配段 ∩ 测试段 = ∅ for all %d (K,seed) splits — PASS"
             % len(out["leak_checks"]))
    # 最优方法
    best = []
    for K in ks:
        rs = [r for r in out["summary"] if r["K"] == K]
        if rs:
            b = max(rs, key=lambda r: r["acc"])
            best.append("%s=%s(%.3f)" % (K, b["method"], b["acc"]))
    L.append("")
    L.append("**Best per K**: " + ", ".join(best))
    with open(OUT_TAB, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("[tab]", OUT_TAB)


if __name__ == "__main__":
    main()
