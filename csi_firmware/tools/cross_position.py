# -*- coding: utf-8 -*-
r"""
跨位置泛化改进实验

对比三种特征方案：
  A. 原始幅度（现状，11.5%）
  B. CSI-Bench 归一化：Ĥ = |H|² / Σ_k|H|²   （逐时刻、逐子载波）
  C. B + 去掉所有绝对量特征

目标：验证"绝对信号强度导致跨位置失效"这个假设。
"""
import sys
import glob

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import warnings
warnings.filterwarnings("ignore")

import numpy as np
from csi_io import load_csi_csv

CLASSES = [
    ("empty", "无人"), ("walk", "行走"), ("run", "跑步"),
    ("turn", "转身"), ("jump", "跳跃"), ("wave", "挥手"),
    ("squat", "蹲下"), ("fall", "跌倒"),
]
CNAMES = [c[1] for c in CLASSES]


# ---------- 三种归一化 ----------
def norm_raw(amp):
    """A. 原始幅度"""
    return amp


def norm_csibench(amp):
    """B. CSI-Bench: 逐时刻按子载波总功率归一化"""
    p = amp.astype(np.float64) ** 2
    s = p.sum(axis=1, keepdims=True) + 1e-9
    return (p / s).astype(np.float32)


def norm_robust(amp):
    """C. 逐时刻除以该时刻均值（等价于去绝对电平，保留相对形状）"""
    m = amp.mean(axis=1, keepdims=True) + 1e-9
    return (amp / m).astype(np.float32)


# ---------- 特征 ----------
def feats(amp, drop_abs=False):
    d = np.diff(amp, axis=0)
    v = []
    for x in (amp.std(axis=0), np.abs(d).mean(axis=0), amp.mean(axis=0)):
        v += [x.mean(), x.std(), np.percentile(x, 90),
              np.percentile(x, 10)]
        if not drop_abs:
            v += [x.max(), x.min()]
    v += [np.sqrt(np.mean(d ** 2)), np.percentile(np.abs(d), 95)]
    # 频谱形状特征（位置无关）
    prof = amp.mean(axis=0)
    prof = prof / (prof.mean() + 1e-9)
    v += [prof.std(), np.percentile(prof, 90), np.percentile(prof, 10)]
    if not drop_abs:
        v += [amp.mean(), amp.std()]
    return np.array(v, dtype=np.float32)


def build(session, normfn, drop_abs, with_rssi=False):
    X, y = [], []
    for ci, (tag, cn) in enumerate(CLASSES):
        for f in sorted(glob.glob(f"raw/{session}_{tag}_*.csv")):
            try:
                ts, rssi, amp, ph = load_csi_csv(f, want_phase=False)
            except Exception:
                continue
            if len(amp) < 1500:
                continue
            A = normfn(amp)
            v = feats(A, drop_abs=drop_abs)
            if with_rssi:
                r = np.asarray(rssi, dtype=np.float32)
                v = np.concatenate([v, [r.mean(), r.std(),
                                        r.max() - r.min()]])
            X.append(v)
            y.append(ci)
    return np.array(X), np.array(y)


def run(name, normfn, drop_abs, with_rssi):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import cross_val_score, StratifiedKFold
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.metrics import accuracy_score, balanced_accuracy_score

    X1, y1 = build("p1", normfn, drop_abs, with_rssi)
    X2, y2 = build("p2", normfn, drop_abs, with_rssi)
    if len(X1) < 10 or len(X2) < 10:
        print(f"  {name:<32} 数据不足")
        return None

    mk = lambda: make_pipeline(
        StandardScaler(),
        RandomForestClassifier(n_estimators=400, random_state=0))
    cv = StratifiedKFold(5, shuffle=True, random_state=0)

    a1 = cross_val_score(mk(), X1, y1, cv=cv, scoring="accuracy").mean()
    a2 = cross_val_score(mk(), X2, y2, cv=cv, scoring="accuracy").mean()

    clf = mk()
    clf.fit(X1, y1)
    yp = clf.predict(X2)
    cross = accuracy_score(y2, yp)
    cross_b = balanced_accuracy_score(y2, yp)

    print(f"  {name:<32}{a1*100:>8.1f}%{a2*100:>8.1f}%"
          f"{cross*100:>8.1f}%{cross_b*100:>9.1f}%")
    return {"P1": a1, "P2": a2, "cross": cross, "cross_b": cross_b,
            "X1": X1.shape[1]}


def main():
    print("=" * 78)
    print("跨位置泛化改进实验（P1 训练 → P2 测试）")
    print("=" * 78)
    print()
    print(f"  {'方案':<32}{'P1自测':>9}{'P2自测':>9}{'跨位置':>9}{'平衡':>10}")
    print("  " + "-" * 68)

    results = {}
    results["A"] = run("A 原始幅度（基线）", norm_raw, False, False)
    results["B"] = run("B CSI-Bench 归一化", norm_csibench, False, False)
    results["C"] = run("C 稳健归一化", norm_robust, False, False)
    results["D"] = run("D CSI-Bench + 去绝对量", norm_csibench, True, False)
    results["E"] = run("E 稳健归一化 + 去绝对量", norm_robust, True, False)
    results["F"] = run("F C/B 归一 + RSSI 统计", norm_csibench, False, True)

    print()
    base = results.get("A")
    if base:
        print("=" * 78)
        print("改进幅度（相对基线 A）")
        print("=" * 78)
        for k, r in results.items():
            if k == "A" or not r:
                continue
            d = (r["cross"] - base["cross"]) * 100
            mark = "⬆" if d > 0 else "⬇"
            print(f"  {k} 跨位置 {(r['cross']*100):.1f}%  "
                  f"({mark} {d:+.1f} 点)   特征 {r['X1']} 维")

    print()
    print("=" * 78)
    print("结论")
    print("=" * 78)
    best = max([(k, r["cross"]) for k, r in results.items() if r],
               key=lambda t: t[1])
    print(f"  基线跨位置: {base['cross']*100:.1f}%")
    print(f"  最佳方案  : {best[0]}  →  {best[1]*100:.1f}%")
    if best[1] > base["cross"] * 1.5:
        print()
        print("  => 归一化显著改善跨位置泛化！")
        print("     说明：绝对信号强度是跨位置失效的主要原因。")
    else:
        print()
        print("  => 归一化改善有限，跨位置失效还有其他原因")
        print("     （多径结构变化、动作执行差异等）")
    print("=" * 78)


if __name__ == "__main__":
    main()
