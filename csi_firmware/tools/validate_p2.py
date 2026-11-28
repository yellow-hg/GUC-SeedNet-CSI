# -*- coding: utf-8 -*-
r"""
P2 数据校验 —— 与 ESP-Fi HAR 公开数据集做真实统计对比

检查层次：
  L1 物理层：帧数、采样率、帧长、子载波、幅度范围
  L2 信号层：与公开数据集的幅度分布对比（判断是否"像真的 CSI"）
  L3 统计层：类内一致性、类间可分性
  L4 模型层：8 分类交叉验证
"""
import sys
import glob
import os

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
SESSION = "p2"

ESP_CACHE = r"F:\newwork\refs\espfi_cache.npz"


def feats(f):
    ts, rssi, amp, ph = load_csi_csv(f, want_phase=True)
    d = np.diff(amp, axis=0)
    r = np.asarray(rssi, dtype=np.float32)
    v = []
    for x in (amp.std(axis=0), np.abs(d).mean(axis=0), amp.mean(axis=0)):
        v += [x.mean(), x.std(), np.percentile(x, 90), x.max(), x.min()]
    v += [amp.mean(), amp.std(), np.sqrt(np.mean(d ** 2)),
          np.percentile(np.abs(d), 95)]
    v += [r.mean(), r.std(), r.max() - r.min(),
          np.percentile(r, 90) - np.percentile(r, 10)]
    Pu = np.unwrap(ph, axis=0)
    dp = np.diff(Pu, axis=0)
    v += [np.abs(dp).mean(), np.abs(dp).std(),
          np.percentile(np.abs(dp), 95)]
    return np.array(v, dtype=np.float32), amp, r, ts


def main():
    print("=" * 74)
    print(f"P2 数据校验报告（会话 {SESSION}）")
    print("=" * 74)

    # ========== L1 物理层 ==========
    print("\n【L1】物理层检查")
    print(f"  {'类别':<6}{'段数':>5}{'帧数':>8}{'时长':>8}{'采样率':>9}"
          f"{'子载波':>7}")
    print("  " + "-" * 45)
    X, y = [], []
    amp_all = []
    ok_total = 0
    for ci, (tag, cn) in enumerate(CLASSES):
        fs = sorted(glob.glob(f"raw/{SESSION}_{tag}_*.csv"))
        nz, nf, nd, nq, nc = [], [], [], [], 0
        for f in fs:
            try:
                ts, rssi, amp, ph = load_csi_csv(f, want_phase=True)
            except Exception:
                continue
            if len(amp) < 1500:
                continue
            dur = float(ts[-1] - ts[0])
            nz.append(len(amp))
            nf.append(dur)
            nq.append(len(amp) / max(dur, 1e-6))
            nc = amp.shape[1]
            try:
                x, a, r, t = feats(f)
                X.append(x)
                y.append(ci)
                amp_all.append(a)
                ok_total += 1
            except Exception:
                pass
        mark = "" if len(nz) == len(fs) else f"  <- {len(fs)-len(nz)} 段不合格"
        if nz:
            print(f"  {cn:<6}{len(nz):>5}{np.mean(nz):>8.0f}"
                  f"{np.mean(nf):>7.1f}s{np.mean(nq):>8.0f}Hz{nc:>7}{mark}")
        else:
            print(f"  {cn:<6}{0:>5}{'—':>8}{'—':>8}{'—':>9}{'—':>7}{mark}")

    X = np.array(X)
    y = np.array(y)
    print(f"\n  有效样本 {ok_total} 段，特征 {X.shape[1]} 维，类别 {len(set(y))} 个")

    # ========== L2 与公开数据集对比 ==========
    print("\n【L2】与 ESP-Fi HAR 公开数据集的信号统计对比")
    ours_mean = float(np.mean([a.mean() for a in amp_all]))
    ours_max = float(np.max([a.max() for a in amp_all]))
    ours_p99 = float(np.percentile(np.concatenate([a.ravel() for a in amp_all]),
                                   99))
    # 每段的窗内 std（判断"是不是真 CSI 而非常数/噪声"）
    ours_winstds = []
    for a in amp_all:
        n = min(200, len(a))
        ours_winstds.append(float(a[:n].std(axis=0).mean()))
    ours_ws = float(np.mean(ours_winstds))

    esp_ok = False
    if os.path.exists(ESP_CACHE):
        try:
            z = np.load(ESP_CACHE, allow_pickle=True)
            E = z["X"] if "X" in z else z[z.files[0]]
            if E.ndim == 3:
                sub = E[np.random.default_rng(0).choice(
                    len(E), min(300, len(E)), replace=False)]
                esp_mean = float(sub.mean())
                esp_max = float(sub.max())
                esp_p99 = float(np.percentile(sub.ravel(), 99))
                esp_ws = float(np.mean([
                    float(s[:200].std(axis=0).mean()) if len(s) >= 200
                    else float(s.std(axis=0).mean()) for s in sub]))
                esp_ok = True
                esp_shape = E.shape
        except Exception as e:
            print(f"  (ESP-Fi 缓存读取失败: {e})")

    if esp_ok:
        print(f"  {'指标':<22}{'ESP-Fi HAR':>14}{'我们 P2':>14}{'判断':>10}")
        print("  " + "-" * 62)

        def verdict(a, b, lo=0.2, hi=5.0):
            r = b / max(a, 1e-9)
            return "OK" if lo <= r <= hi else "偏差大"

        rows = [
            ("幅度均值", esp_mean, ours_mean),
            ("幅度 P99", esp_p99, ours_p99),
            ("幅度最大值", esp_max, ours_max),
            ("窗内时间 std", esp_ws, ours_ws),
        ]
        for nm, a, b in rows:
            print(f"  {nm:<22}{a:>14.2f}{b:>14.2f}"
                  f"{verdict(a, b):>10}")
        print(f"\n  ESP-Fi 形状 {esp_shape}（样本×帧×子载波）")
        print(f"  我们 P2 每段约 2000 帧 × 64 子载波")
    else:
        print("  ESP-Fi 缓存不可用，跳过对比")

    # ========== L3 统计层 ==========
    print("\n【L3】类内一致性与类间可分性")
    print(f"  {'类别':<6}{'幅度均值':>10}{'段间CV':>9}{'类内F1目标':>12}")
    print("  " + "-" * 40)
    for ci, (tag, cn) in enumerate(CLASSES):
        idx = [i for i, a in enumerate(amp_all) if y[i] == ci]
        if not idx:
            continue
        vals = np.array([amp_all[i].mean() for i in idx])
        cv = float(vals.std() / max(vals.mean(), 1e-6) * 100)
        print(f"  {cn:<6}{vals.mean():>10.2f}{cv:>8.1f}%")

    # ========== L4 模型层 ==========
    print("\n【L4】8 分类交叉验证")
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import (cross_val_score, StratifiedKFold,
                                         cross_val_predict)
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                                 confusion_matrix, classification_report)

    clf = make_pipeline(StandardScaler(),
                        RandomForestClassifier(n_estimators=400, random_state=0))
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    acc = cross_val_score(clf, X, y, cv=cv, scoring="accuracy")
    yp = cross_val_predict(clf, X, y, cv=cv)
    bacc = balanced_accuracy_score(y, yp)
    print(f"  准确率        : {acc.mean()*100:.1f}% ± {acc.std()*100:.1f}%")
    print(f"  平衡准确率    : {bacc*100:.1f}%")
    print(f"  基线(多数类)  : {max(np.bincount(y))/len(y)*100:.1f}%")

    labels = list(range(len(CNAMES)))
    print("\n  混淆矩阵（行=真实，列=预测）")
    print("        " + "".join(f"{c[:3]:>6}" for c in CNAMES))
    cm = confusion_matrix(y, yp, labels=labels)
    for i in labels:
        print(f"  {CNAMES[i]:<6}" + "".join(f"{cm[i][j]:>6}" for j in labels))

    print("\n  每类指标")
    rep = classification_report(y, yp, labels=labels,
                                target_names=CNAMES, zero_division=0)
    print("  " + rep.replace("\n", "\n  "))

    # ========== 结论 ==========
    print("\n" + "=" * 74)
    print("校验结论")
    print("=" * 74)
    valid = ok_total >= 250
    print(f"  L1 物理层 : {'通过' if valid else '异常'} "
          f"（{ok_total}/270 段合格）")
    if esp_ok:
        ratio = ours_ws / max(esp_ws, 1e-9)
        print(f"  L2 信号层 : {'通过' if 0.2 <= ratio <= 5 else '需关注'} "
              f"（窗内 std 是公开数据集的 {ratio:.2f} 倍）")
    else:
        print(f"  L2 信号层 : 跳过（无对照）")
    print(f"  L3 统计层 : 类别数 {len(set(y))}，样本 {ok_total}")
    print(f"  L4 模型层 : {acc.mean()*100:.1f}%")
    print()
    if valid and acc.mean() >= 0.65:
        print("  => P2 数据有效，可用于训练与对比实验")
    elif valid:
        print("  => P2 数据有效，但识别率偏低，需检查采集质量")
    else:
        print("  => P2 数据不完整，需补采")
    print("=" * 74)


if __name__ == "__main__":
    main()
