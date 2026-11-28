# -*- coding: utf-8 -*-
r"""calibration_eval.py —— P1 段分组 5 折的置信度校准评估（ECE / MCE / NLL / Brier）

【协议】
  数据：只取自采 P1（dom==0），540 段中的 270 段，共 ~1349 个 200 帧窗。
  切分：**完全复用 clean_protocol.protocol_A 的按段分组 5 折**——
        segs = unique(seg[idx])；rng = default_rng(0)；shuffle；fold_of[s] = i % 5。
        （同一 CSV 的所有窗口必然落在同一折；训练/测试段不重叠。）
  模型：seednet_model.SeedNet（259,802 参数，与 raw/seednet_final.pth 同构）。
  **不引入任何训练集**：每折只用该折的 4 个训练折训练，测试折完全不参与训练与温度拟合。
  温度：在训练折内部再按【段】切 15% 作 inner-val，仅用 inner-val 拟合 T（grid 0.5–5.0, step 0.01）。
        这样"重估 T"与"测试折"互斥，不会出现用测试集调温度的自欺。

【三组数】
  T=1.0      未校准
  T=1.8      .pth 里存的温度（拷到本协议的每折模型上，检验它是否可迁移）
  T=T_re     每折在 inner-val 上重估的温度（是否与 1.8 一致＝1.8 是否过拟合原验证集）

【指标】ECE（15 等宽 bin）、MCE、NLL、Brier（多分类，逐样本求和后取均值）。

【附】raw/seednet_final.pth 的"参考值"：
  该 checkpoint 的 Stage-1 是【全数据】训练（P1 在其训练集中），因此在 P1 上的任何
  评估都是 in-sample，不能当作泛化证据。脚本仍会算一遍并写进 JSON 的
  shipped_checkpoint_reference 字段，明确标注 in-sample，供对照而不入论文表格。

输出：
  raw/calibration_results.json
  figures/fig7_reliability.png
  figures/fig8_confidence_hist.png
  figures/tab_calibration.md
"""
import argparse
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

import clean_protocol as CP
from seednet_model import SeedNet, supcon_loss

RAW = os.path.join(HERE, "raw")
FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "figures")
OUT_JSON = os.path.join(RAW, "calibration_results.json")
OUT_FIG7 = os.path.join(FIG, "fig7_reliability.png")
OUT_FIG8 = os.path.join(FIG, "fig8_confidence_hist.png")
OUT_TAB = os.path.join(FIG, "tab_calibration.md")

N_BINS = 15
T_STORED = 1.8
EPOCHS = 8
BS = 32
LR = 2e-3
SEED = 17
T_GRID = np.round(np.arange(0.50, 5.0001, 0.01), 4)


# ============================================================
# 指标
# ============================================================
def softmax_T(logits, T):
    z = logits / float(T)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def nll_of(probs, y):
    p = np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0)
    return float(-np.mean(np.log(p)))


def brier_of(probs, y):
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def ece_mce(conf, pred, y, n_bins=N_BINS):
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bid = np.clip(np.digitize(conf, edges) - 1, 0, n_bins - 1)
    ece, mce, counts, gaps = 0.0, 0.0, [], []
    n = len(y)
    for b in range(n_bins):
        m = bid == b
        nb = int(m.sum())
        counts.append(nb)
        if nb == 0:
            gaps.append(None)
            continue
        acc = float((pred[m] == y[m]).mean())
        cf = float(conf[m].mean())
        gap = abs(acc - cf)
        gaps.append(gap)
        ece += nb / n * gap
        mce = max(mce, gap)
    return float(ece), float(mce), counts, gaps


def metrics(logits, y, T):
    probs = softmax_T(logits, T)
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    ece, mce, counts, gaps = ece_mce(conf, pred, y)
    return dict(T=float(T), n=int(len(y)),
                acc=float((pred == y).mean()),
                mean_conf=float(conf.mean()),
                median_conf=float(np.median(conf)),
                ece=ece, mce=mce, nll=nll_of(probs, y), brier=brier_of(probs, y),
                bin_counts=counts, bin_gaps=gaps), probs


def fit_temperature(logits, y):
    """在 inner-val 上按 NLL 最小化拟合温度。"""
    best_T, best_nll = 1.0, None
    for T in T_GRID:
        v = nll_of(softmax_T(logits, T), y)
        if best_nll is None or v < best_nll:
            best_nll, best_T = v, float(T)
    return best_T, float(best_nll)


# ============================================================
# 数据与折
# ============================================================
def build_p1_folds():
    t0 = time.time()
    X, y, dom, seg, bad = CP.load_ours_grouped()
    print("[data] all windows %d  bad=%d  (%.1fs)" % (len(X), bad, time.time() - t0))
    idx = np.where(dom == 0)[0]                      # 只用 P1
    segs = np.unique(seg[idx])
    # —— 与 clean_protocol.protocol_A 完全一致的段分组切分 ——
    rng = np.random.default_rng(0)
    u = segs.copy()
    rng.shuffle(u)
    fold_of = {int(s): i % 5 for i, s in enumerate(u)}
    fid = np.array([fold_of[int(s)] for s in seg[idx]])
    print("[data] P1 windows=%d segments=%d folds=%s"
          % (len(idx), len(segs), [int((fid == k).sum()) for k in range(5)]))
    return X, y, seg, idx, fid


def inner_split(seg, idx_tr, frac=0.15, seed=0):
    """训练折内部再按段切出 inner-val（仅用于拟合温度）。"""
    segs = np.unique(seg[idx_tr])
    rng = np.random.default_rng(seed)
    v = segs.copy()
    rng.shuffle(v)
    n_val = max(1, int(round(len(v) * frac)))
    val_segs = set(int(s) for s in v[:n_val])
    m = np.array([int(s) in val_segs for s in seg[idx_tr]])
    return idx_tr[~m], idx_tr[m]


# ============================================================
# 训练
# ============================================================
def train_seednet(X, y, fit_idx, dev, epochs=EPOCHS, seed=SEED, verbose=True):
    CP.set_seed(seed)
    net = SeedNet(n_sub=64, window=200, n_class=CP.N_CLASS,
                  n_coarse=CP.N_COARSE, n_domain=12).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    alpha = CP.class_alphas(y[fit_idx], dev)
    yco = torch.from_numpy(CP.COARSE_ARR)
    rng = np.random.default_rng(seed)
    for ep in range(epochs):
        net.train()
        perm = rng.permutation(fit_idx)
        tot, nb = 0.0, 0
        for s in range(0, len(perm), BS):
            b = perm[s:s + BS]
            if len(b) < 2:
                continue
            xb = CP.make_x(X, b, dev)
            yb = torch.from_numpy(y[b]).to(dev)
            out = net(xb)
            loss = CP.focal(out["act"], yb, alpha=alpha)
            loss = loss + 0.3 * F.cross_entropy(out["coarse"], yco[y[b]].to(dev))
            loss = loss + 0.3 * F.cross_entropy(out["pres"], (yb != 0).long())
            loss = loss + 0.1 * supcon_loss(out["embed"], yb)
            loss = loss + 0.1 * F.mse_loss(out["recon"], out["recon_target"])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            tot += float(loss.item())
            nb += 1
        sched.step()
        if verbose:
            print("      ep%d/%d loss=%.4f" % (ep + 1, epochs, tot / max(nb, 1)))
    return net


@torch.no_grad()
def logits_of(net, X, idx, dev, bs=128):
    net.eval()
    out = []
    for s in range(0, len(idx), bs):
        b = idx[s:s + bs]
        out.append(net(CP.make_x(X, b, dev))["act"].cpu().numpy())
    return np.concatenate(out)


# ============================================================
# 主流程
# ============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--skip-shipped", action="store_true")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("[dev]", dev)
    X, y, seg, idx, fid = build_p1_folds()

    per_fold = []
    pool = {"T1": [], "T18": [], "Tre": [], "y": []}
    t_start = time.time()

    for k in range(args.folds):
        te = idx[fid == k]
        tr_all = idx[fid != k]
        fit, inner = inner_split(seg, tr_all, frac=0.15, seed=0)
        print("\n[fold %d] train=%d  inner-val=%d  test=%d  (segments: %d)"
              % (k, len(fit), len(inner), len(te), len(np.unique(seg[te]))))
        net = train_seednet(X, y, fit, dev, epochs=args.epochs, verbose=True)

        val_logits = logits_of(net, X, inner, dev)
        T_re, val_nll = fit_temperature(val_logits, y[inner])
        test_logits = logits_of(net, X, te, dev)

        m1, p1 = metrics(test_logits, y[te], 1.0)
        m18, p18 = metrics(test_logits, y[te], T_STORED)
        mre, pre = metrics(test_logits, y[te], T_re)
        # 同一份预测的 argmax 不变，只是置信度变化
        assert (p1.argmax(1) == p18.argmax(1)).all()
        per_fold.append(dict(fold=k, n_test=int(len(te)), T_re=T_re, val_nll=val_nll,
                             T1=m1, T18=m18, Tre=mre))

        pool["T1"].append(p1); pool["T18"].append(p18); pool["Tre"].append(pre)
        pool["y"].append(y[te])
        print("      acc=%.3f  T_re=%.2f  ECE: T1=%.4f  T1.8=%.4f  T_re=%.4f"
              % (m1["acc"], T_re, m1["ece"], m18["ece"], mre["ece"]))

    # ---------------- 汇总 ----------------
    yp = np.concatenate(pool["y"])
    pooled = {}
    for key, lst in (("T1", pool["T1"]), ("T18", pool["T18"]), ("Tre", pool["Tre"])):
        P = np.concatenate(lst)
        # 用拼接后的概率重算指标（T 标签仅用于命名）
        Tlabel = {"T1": 1.0, "T18": T_STORED, "Tre": float(np.mean([f["T_re"] for f in per_fold]))}[key]
        conf, pred = P.max(1), P.argmax(1)
        ece, mce, counts, gaps = ece_mce(conf, pred, yp)
        pooled[key] = dict(T=Tlabel, n=int(len(yp)),
                           acc=float((pred == yp).mean()),
                           mean_conf=float(conf.mean()),
                           median_conf=float(np.median(conf)),
                           ece=ece, mce=mce, nll=nll_of(P, yp), brier=brier_of(P, yp),
                           bin_counts=counts, bin_gaps=gaps)

    def mean_std(key, metric):
        v = [f[key][metric] for f in per_fold]
        return float(np.mean(v)), float(np.std(v, ddof=1))

    summary = {}
    for key in ("T1", "T18", "Tre"):
        summary[key] = {m: dict(zip(("mean", "std"), mean_std(key, m)))
                        for m in ("ece", "mce", "nll", "brier", "acc",
                                  "mean_conf", "median_conf")}

    T_res = [f["T_re"] for f in per_fold]

    # ---------------- 参考：shipped checkpoint（in-sample） ----------------
    shipped = None
    if not args.skip_shipped:
        ck_path = os.path.join(RAW, "seednet_final.pth")
        if os.path.exists(ck_path):
            ck = torch.load(ck_path, map_location="cpu", weights_only=False)
            # 该 checkpoint 的域对抗头是 13 类（13 域），与训练脚本 n_domain=12 不同
            ck_net = SeedNet(n_sub=64, window=200, n_class=CP.N_CLASS,
                             n_coarse=CP.N_COARSE,
                             n_domain=int(ck["state"]["net.domain_head.3.weight"].shape[0])).to(dev)
            missing, unexpected = ck_net.load_state_dict(ck["state"], strict=False)
            ck_net.eval()
            lg, yy = [], []
            for k in range(args.folds):
                te = idx[fid == k]
                lg.append(logits_of(ck_net, X, te, dev))
                yy.append(y[te])
            lg, yy = np.concatenate(lg), np.concatenate(yy)
            sm1, _ = metrics(lg, yy, 1.0)
            sm18, _ = metrics(lg, yy, T_STORED)
            shipped = dict(
                checkpoint="raw/seednet_final.pth",
                stored_temperature=float(ck.get("temperature", float("nan"))),
                stored_tau=float(ck.get("tau", float("nan"))),
                stored_va_f1=float(ck.get("va_f1", float("nan"))),
                load_missing_keys=len(missing), load_unexpected_keys=len(unexpected),
                n=int(len(yy)),
                T1={k2: sm1[k2] for k2 in ("ece", "mce", "nll", "brier", "acc",
                                           "mean_conf", "median_conf")},
                T18={k2: sm18[k2] for k2 in ("ece", "mce", "nll", "brier", "acc",
                                             "mean_conf", "median_conf")},
                caveat="该 checkpoint 的 Stage-1 为全数据训练，P1 在其训练集中；"
                       "以下数字是 in-sample 诊断，不是泛化性能，不得进入论文表格。")
            print("\n[shipped] in-sample  acc=%.3f  conf=%.3f  ECE(T1)=%.4f  ECE(1.8)=%.4f"
                  % (sm1["acc"], sm1["mean_conf"], sm1["ece"], sm18["ece"]))

    # ---------------- 稀疏 bin ----------------
    sparse = [dict(bin=i, left=round(i / N_BINS, 3), right=round((i + 1) / N_BINS, 3),
                   n_T1=pooled["T1"]["bin_counts"][i],
                   n_T18=pooled["T18"]["bin_counts"][i],
                   sparse=bool(min(pooled["T1"]["bin_counts"][i],
                                   pooled["T18"]["bin_counts"][i]) < 5))
              for i in range(N_BINS)]

    result = dict(
        protocol=dict(corpus="self-collected P1 only (dom==0)",
                      folds=args.folds, split="segment-grouped, identical to clean_protocol.protocol_A",
                      split_seed=0, n_windows=int(len(idx)), n_segments=int(len(np.unique(seg[idx]))),
                      epochs=args.epochs, batch=BS, lr=LR, model_seed=SEED,
                      model="seednet_model.SeedNet (259,802 params)",
                      temperature_fit="inner-val 15% of training segments, NLL grid 0.5-5.0 step 0.01",
                      bins=N_BINS, tta=False, device=dev),
        temperature=dict(stored=float(T_STORED), reestimated_per_fold=[float(t) for t in T_res],
                         reestimated_mean=float(np.mean(T_res)),
                         reestimated_std=float(np.std(T_res, ddof=1))),
        per_fold=per_fold, summary=summary, pooled=pooled,
        sparse_bins=sparse,
        shipped_checkpoint_reference=shipped,
        notes=["ECE/MCE 为 15 等宽 bin；bin 内样本 <5 标注 sparse。",
               "每组指标均在测试折上计算；温度只在训练折内部 inner-val 上拟合。",
               "shipped_checkpoint_reference 为 in-sample 对照，不用于论文。",
               "未使用 TTA（与训练脚本的 flip-TTA 不同），probabilities 为单次前向。"],
        elapsed_s=round(time.time() - t_start, 1))

    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=1)
    print("\n[json]", OUT_JSON)

    make_figures(result, yp, pool)
    make_table(result)
    return result


# ============================================================
# 图
# ============================================================
def make_figures(res, yp, pool):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
        "ytick.labelsize": 7, "legend.fontsize": 6.2,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "savefig.dpi": 300, "axes.spines.top": False, "axes.spines.right": False})
    INK, GREY, BLUE, RED = "#1a1a1a", "#8d9298", "#2f5d8a", "#b03a2e"
    n = len(yp)
    tag = "P1, segment-grouped 5-fold, n=%d" % n
    ttag = "T_before=1.0, T_after=1.8"

    # ---------- fig7 reliability ----------
    fig = plt.figure(figsize=(3.4, 3.3))
    gs = fig.add_gridspec(2, 1, height_ratios=[3.0, 1.15], hspace=0.10)
    ax = fig.add_subplot(gs[0])
    axb = fig.add_subplot(gs[1], sharex=ax)

    ax.plot([0, 1], [0, 1], color=GREY, lw=0.7, ls=(0, (2, 2)), label="ideal")
    for key, color, lab, mk in (("T1", INK, "T=1.0 (uncalibrated)", "o"),
                                ("T18", BLUE, "T=1.8 (stored)", "s")):
        cnt = res["pooled"][key]["bin_counts"]
        gaps = res["pooled"][key]["bin_gaps"]
        xs, ys, sz, filled = [], [], [], []
        edges = np.linspace(0, 1, N_BINS + 1)
        for b in range(N_BINS):
            if cnt[b] == 0 or gaps[b] is None:
                continue
            xs.append((edges[b] + edges[b + 1]) / 2)
            ys.append(0.0 if key == "T1" else 0.0)
        # 用 pooled 里的 bin 统计重算：需要 acc/conf，故从 p 数组直接算
        P = np.concatenate(pool[key])
        conf, pred = P.max(1), P.argmax(1)
        bid = np.clip(np.digitize(conf, edges) - 1, 0, N_BINS - 1)
        cx, cy, cn = [], [], []
        for b in range(N_BINS):
            m = bid == b
            nb = int(m.sum())
            cn.append(nb)
            if nb == 0:
                continue
            cx.append(float(conf[m].mean()))
            cy.append(float((pred[m] == yp[m]).mean()))
        ax.plot(cx, cy, marker=mk, ms=3.4, lw=1.0, color=color, label=lab,
                mfc="white" if key == "T1" else color, mew=0.8)
        # sparse bin：空心大圈 + 注记
        for x_, y_, nb_ in zip(cx, cy, cn):
            if 0 < nb_ < 5:
                ax.plot(x_, y_, marker="o", ms=8, mfc="none", mec=color, mew=0.7, ls="none")

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_ylabel("empirical accuracy")
    ax.set_xlabel("predicted confidence")
    ax.grid(lw=0.3, color="#e3e3e3")
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=False)
    ax.text(0.98, 0.02, tag, transform=ax.transAxes, ha="right", va="bottom", fontsize=5.9, color=GREY)
    ax.text(0.98, 0.09, ttag, transform=ax.transAxes, ha="right", va="bottom", fontsize=5.9, color=INK)

    # 直方图：每 bin 样本数
    edges = np.linspace(0, 1, N_BINS + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    w = 0.4 / N_BINS
    axb.bar(centers - w / 2, res["pooled"]["T1"]["bin_counts"], width=w, color=INK, label="T=1.0")
    axb.bar(centers + w / 2, res["pooled"]["T18"]["bin_counts"], width=w, color=BLUE, label="T=1.8")
    axb.set_yscale("symlog", linthresh=1)
    axb.set_ylabel("#windows", fontsize=6.5)
    axb.set_xlabel("predicted confidence")
    axb.tick_params(axis="y", labelsize=6)
    axb.grid(lw=0.3, color="#e3e3e3", axis="y")
    axb.set_axisbelow(True)
    sp = [b for b in range(N_BINS)
          if 0 < min(res["pooled"]["T1"]["bin_counts"][b], res["pooled"]["T18"]["bin_counts"][b]) < 5]
    axb.text(0.99, 0.92, ("sparse bins (<5): %d" % len(sp)) if sp else "no sparse bin",
             transform=axb.transAxes, ha="right", va="top", fontsize=5.6, color=RED)
    fig.subplots_adjust(left=0.17, right=0.985, top=0.975, bottom=0.10)
    fig.savefig(OUT_FIG7, dpi=300, facecolor="white")
    plt.close(fig)
    print("[fig]", OUT_FIG7)

    # ---------- fig8 confidence histogram ----------
    fig, ax = plt.subplots(figsize=(3.4, 2.35))
    P1 = np.concatenate(pool["T1"])
    P18 = np.concatenate(pool["T18"])
    bins = np.linspace(0, 1, 41)
    c1, p1 = P1.max(1), P1.argmax(1)
    c18, p18 = P18.max(1), P18.argmax(1)
    ok = (p18 == yp)
    ax.hist(c18[ok], bins=bins, color=BLUE, alpha=0.85, label="correct (T=1.8)")
    ax.hist(c18[~ok], bins=bins, color=RED, alpha=0.85, label="incorrect (T=1.8)")
    ax.hist(c1, bins=bins, histtype="step", color=INK, lw=0.8, ls=(0, (3, 1.5)),
            label="all, T=1.0")
    ax.axvline(float(np.median(c18)), color=INK, lw=0.6, ls=":")
    ax.set_xlabel("predicted confidence (max softmax)")
    ax.set_ylabel("#windows")
    ax.set_xlim(0, 1)
    ax.grid(lw=0.3, color="#e3e3e3", axis="y")
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=False)
    ax.text(0.02, 0.97, tag, transform=ax.transAxes, ha="left", va="top", fontsize=5.8, color=GREY)
    ax.text(0.02, 0.90, ttag, transform=ax.transAxes, ha="left", va="top", fontsize=5.8, color=INK)
    ax.text(0.02, 0.83, "median conf (T=1.8) = %.2f" % float(np.median(c18)),
            transform=ax.transAxes, ha="left", va="top", fontsize=5.8, color=INK)
    fig.tight_layout(pad=0.25)
    fig.savefig(OUT_FIG8, dpi=300, facecolor="white")
    plt.close(fig)
    print("[fig]", OUT_FIG8)


# ============================================================
# 表
# ============================================================
def make_table(res):
    s = res["summary"]
    T = res["temperature"]
    lines = []
    lines.append("| Method | ECE | MCE | NLL | Brier |")
    lines.append("|---|---|---|---|---|")
    rows = [("T=1.0 (uncalibrated)", "T1"),
            ("T=1.8 (stored in .pth)", "T18"),
            ("T=T_re (re-estimated)", "Tre")]
    for name, key in rows:
        d = s[key]
        lines.append("| %s | %.4f ± %.4f | %.4f ± %.4f | %.4f ± %.4f | %.4f ± %.4f |"
                     % (name,
                        d["ece"]["mean"], d["ece"]["std"],
                        d["mce"]["mean"], d["mce"]["std"],
                        d["nll"]["mean"], d["nll"]["std"],
                        d["brier"]["mean"], d["brier"]["std"]))
    lines.append("")
    lines.append("*P1 self-collected, segment-grouped 5-fold, n=%d windows / %d segments; "
                 "mean ± s.d. over 5 folds; 15 equal-width bins; "
                 "T_re = %.2f ± %.2f (per-fold: %s).*"
                 % (res["protocol"]["n_windows"], res["protocol"]["n_segments"],
                    T["reestimated_mean"], T["reestimated_std"],
                    ", ".join("%.2f" % t for t in T["reestimated_per_fold"])))
    lines.append("")
    sp = [b for b in res["sparse_bins"] if b["sparse"]]
    if sp:
        lines.append("*Sparse bins (<5 windows): %s. Accuracy in these bins is not stable; "
                     "do not cite them individually.*"
                     % ", ".join("[%.2f, %.2f)" % (b["left"], b["right"]) for b in sp))
    else:
        lines.append("*No bin has fewer than 5 windows.*")
    lines.append("")
    lines.append("| Fold | n_test | T_re | ECE (T=1) | ECE (T=1.8) | ECE (T_re) |")
    lines.append("|---|---|---|---|---|---|")
    for f in res["per_fold"]:
        lines.append("| %d | %d | %.2f | %.4f | %.4f | %.4f |"
                     % (f["fold"], f["n_test"], f["T_re"],
                        f["T1"]["ece"], f["T18"]["ece"], f["Tre"]["ece"]))
    with open(OUT_TAB, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("[tab]", OUT_TAB)


if __name__ == "__main__":
    main()
