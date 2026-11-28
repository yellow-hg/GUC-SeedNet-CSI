# -*- coding: utf-8 -*-
r"""
P1 数据校验 —— 与公开数据集（ESP-Fi HAR）交叉对比

检查：
  1. 数据完整性（段数、帧数、采样率）
  2. 信号有效性（幅度、RSSI、相位）
  3. 类间可分性（交叉验证）
  4. 与 ESP-Fi HAR 的统计对比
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
    ("empty", "无人", 30),
    ("walk", "行走", 30),
    ("run", "跑步", 30),
    ("turn", "转身", 30),
    ("jump", "跳跃", 30),
    ("wave", "挥手", 30),
    ("squat", "蹲下", 30),
    ("fall", "跌倒", 60),
]


def extract(f):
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
    return np.array(v, dtype=np.float32), amp, rssi


def main():
    print("=" * 74)
    print("P1 数据校验报告")
    print("=" * 74)

    # ---------- 1. 完整性 ----------
    print("\n[1] 数据完整性")
    print(f"  {'类别':<6}{'期望':>6}{'实际':>6}{'帧数均值':>10}{'采样率':>10}")
    print("  " + "-" * 42)
    X, y, names = [], [], []
    total = 0
    for ci, (tag, cn, exp) in enumerate(CLASSES):
        fs = sorted(glob.glob(f"raw/p1_{tag}_*.csv"))
        if not fs:
            print(f"  {cn:<6}{exp:>6}{0:>6}{'—':>10}{'—':>10}")
            continue
        ok = 0
        fr, fq = [], []
        for f in fs:
            try:
                t, r, a, p = load_csi_csv(f)
            except Exception:
                continue
            if len(a) < 1500:
                continue
            dur = float(t[-1] - t[0])
            fr.append(len(a))
            fq.append(len(a) / max(dur, 1e-6))
            ok += 1
        total += ok
        mark = "" if ok == exp else f"  <- 期望 {exp}"
        print(f"  {cn:<6}{exp:>6}{ok:>6}{np.mean(fr):>10.0f}"
              f"{np.mean(fq):>9.0f} Hz{mark}")

    # ---------- 2. 特征与可分性 ----------
    print("\n[2] 信号有效性")
    for tag, cn, _ in CLASSES:
        fs = sorted(glob.glob(f"raw/p1_{tag}_*.csv"))
        amps, rss = [], []
        for f in fs:
            try:
                _, amp, rss_i = extract(f)
            except Exception:
                continue
            amps.append(float(amp.mean()))
            rss.append(np.asarray(rss_i, dtype=float))
        if not amps:
            continue
        r_all = np.concatenate(rss) if rss else np.array([0])
        print(f"  {cn:<6} 幅度均值 {np.mean(amps):>5.2f}  "
              f"段间波动 {np.std(amps)/max(np.mean(amps),1e-6)*100:>4.1f}%  "
              f"RSSI {r_all.mean():>6.1f} dBm")

    # ---------- 3. 分类 ----------
    print("\n[3] 类间可分性")
    for ci, (tag, cn, _) in enumerate(CLASSES):
        for f in sorted(glob.glob(f"raw/p1_{tag}_*.csv")):
            try:
                x, _, _ = extract(f)
            except Exception:
                continue
            X.append(x)
            y.append(ci)
            names.append(cn)
    X = np.array(X)
    y = np.array(y)
    print(f"  样本 {len(y)}，特征 {X.shape[1]} 维，类别 {len(set(y))}")

    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import (cross_val_score,
                                             StratifiedKFold,
                                             cross_val_predict)
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import make_pipeline
        from sklearn.metrics import (confusion_matrix, classification_report,
                                     balanced_accuracy_score)

        clf = make_pipeline(StandardScaler(),
                            RandomForestClassifier(n_estimators=400,
                                                   random_state=0))
        cv = StratifiedKFold(5, shuffle=True, random_state=0)
        acc = cross_val_score(clf, X, y, cv=cv, scoring="accuracy")
        yp = cross_val_predict(clf, X, y, cv=cv)
        bacc = balanced_accuracy_score(y, yp)

        print(f"\n  5 折交叉验证准确率 : {acc.mean()*100:.1f}% "
              f"± {acc.std()*100:.1f}%")
        print(f"  平衡准确率        : {bacc*100:.1f}%")
        print(f"  基线（多数类）    : "
              f"{max(np.bincount(y))/len(y)*100:.1f}%")

        labels = sorted(set(y))
        cn_list = [cn for _, cn, _ in CLASSES]
        print("\n  混淆矩阵（行=真实，列=预测）")
        cm = confusion_matrix(y, yp, labels=labels)
        head = "        " + "".join(f"{cn_list[i][:4]:>7}" for i in labels)
        print(head)
        for i in labels:
            row = cn_list[i]
            vals = "".join(f"{cm[i][j]:>7}" for j in labels)
            print(f"  {row:<6}{vals}")

        print("\n  每类指标")
        rep = classification_report(y, yp, labels=labels,
                                    target_names=[cn_list[i] for i in labels],
                                    zero_division=0)
        print("  " + rep.replace("\n", "\n  "))
    except Exception as e:
        print(f"  分类失败: {e}")

    # ---------- 4. 与 ESP-Fi 对比 ----------
    print("\n[4] 与公开数据集 ESP-Fi HAR 对比")
    print(f"  {'项':<20}{'ESP-Fi HAR':<22}{'我们 P1':<20}")
    print("  " + "-" * 62)
    rows = [
        ("硬件", "ESP32-C3", "ESP32-S3"),
        ("采样率", "~98.5 Hz", "~205 Hz"),
        ("子载波", "52", "64"),
        ("环境数", "4", "1 (P1)"),
        ("受试者", "8", "6"),
        ("类别数", "7", "8"),
        ("总样本", "2240", f"{total}"),
        ("每段时长", "10 s", "10 s"),
        ("数据格式", "幅度", "I/Q (含相位)"),
        ("穿越测试", "无", "有"),
    ]
    for a, b, c in rows:
        print(f"  {a:<20}{b:<22}{c:<20}")

    print("\n  参考成绩（本项目在 ESP-Fi HAR 上自建的 LOSO 8 折；该数据集官方协议为 train/test split）")
    print("    7 类 LOSO       : 47.7% ± 5.9")
    print("    2 类跌倒         : acc 85.2%, AUC 0.759")
    print("    随机 5 折        : 69.3%（比 LOSO 高 21.4 点，说明泄漏严重）")
    print("\n  注意：我们的 5 折是随机划分，会高估。")
    print("       真正的考验是 P2/P3 跨位置测试，以及按人划分的 LOSO。")

    print("\n" + "=" * 74)


if __name__ == "__main__":
    main()
