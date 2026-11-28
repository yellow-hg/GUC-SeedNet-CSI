# -*- coding: utf-8 -*-
r"""
两批数据校验：P1（桌面 75cm） vs P2（40cm）

输出:
  1. 两批数据完整性
  2. 各自 5 折交叉验证
  3. *** P1 训练 → P2 测试 ***（真正的跨位置泛化）
  4. 每类跨位置衰减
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
    return np.array(v, dtype=np.float32)


def load(session):
    X, y, ok = [], [], []
    for ci, (tag, cn) in enumerate(CLASSES):
        fs = sorted(glob.glob(f"raw/{session}_{tag}_*.csv"))
        n = 0
        for f in fs:
            try:
                x = extract(f)
            except Exception:
                continue
            X.append(x)
            y.append(ci)
            n += 1
        ok.append(n)
    return np.array(X), np.array(y), ok


def main():
    print("=" * 72)
    print("两批数据校验：P1 (75cm) vs P2 (40cm)")
    print("=" * 72)

    print("\n[1] 数据完整性")
    print(f"  {'类别':<6}{'P1':>8}{'P2':>8}")
    print("  " + "-" * 22)
    X1, y1, n1 = load("p1")
    X2, y2, n2 = load("p2")
    for i, cn in enumerate(CNAMES):
        flag = "  <- 缺" if (n1[i] == 0 or n2[i] == 0) else ""
        print(f"  {cn:<6}{n1[i]:>8}{n2[i]:>8}{flag}")
    print(f"  {'合计':<6}{len(y1):>8}{len(y2):>8}")

    if len(y2) == 0:
        print("\nP2 没有数据，无法对比")
        return

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import (cross_val_score, StratifiedKFold)
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                                 confusion_matrix, f1_score)

    def mk():
        return make_pipeline(StandardScaler(),
                             RandomForestClassifier(n_estimators=400,
                                                    random_state=0))

    print("\n[2] 各自随机 5 折（同位置自测）")
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    for name, X, y in [("P1", X1, y1), ("P2", X2, y2)]:
        if len(y) < 10:
            continue
        a = cross_val_score(mk(), X, y, cv=cv, scoring="accuracy")
        print(f"  {name}: {a.mean()*100:.1f}% ± {a.std()*100:.1f}%"
              f"   (n={len(y)})")

    print("\n[3] *** P1 训练 → P2 测试 *** 跨位置泛化")
    clf = mk()
    clf.fit(X1, y1)
    yp = clf.predict(X2)
    acc = accuracy_score(y2, yp)
    bacc = balanced_accuracy_score(y2, yp)
    print(f"  准确率        : {acc*100:.1f}%")
    print(f"  平衡准确率    : {bacc*100:.1f}%")
    print(f"  基线(多数类)  : {max(np.bincount(y2))/len(y2)*100:.1f}%")
    drop = None
    a1 = cross_val_score(mk(), X1, y1, cv=cv, scoring="accuracy").mean()
    drop = (a1 - acc) * 100
    print(f"  相对 P1 自测下降: {drop:.1f} 个百分点")

    print("\n[4] 每类跨位置表现（P2 上的召回率）")
    print(f"  {'类别':<6}{'P1自测F1':>10}{'P2跨位置F1':>12}{'衰减':>10}")
    print("  " + "-" * 40)
    from sklearn.model_selection import cross_val_predict
    yp1 = cross_val_predict(mk(), X1, y1, cv=cv)
    f1_p1 = f1_score(y1, yp1, average=None, labels=range(len(CNAMES)),
                     zero_division=0)
    f1_p2 = f1_score(y2, yp, average=None, labels=range(len(CNAMES)),
                     zero_division=0)
    for i, cn in enumerate(CNAMES):
        print(f"  {cn:<6}{f1_p1[i]:>10.2f}{f1_p2[i]:>12.2f}"
              f"{f1_p1[i]-f1_p2[i]:>10.2f}")

    print("\n[5] P2 混淆矩阵（行=真实，列=预测）")
    cm = confusion_matrix(y2, yp, labels=range(len(CNAMES)))
    print("        " + "".join(f"{c[:3]:>6}" for c in CNAMES))
    for i, cn in enumerate(CNAMES):
        if y2.sum() > 0 and (y2 == i).sum() == 0:
            continue
        print(f"  {cn:<6}" + "".join(f"{cm[i][j]:>6}" for j in range(len(CNAMES))))

    print("\n" + "=" * 72)
    print("结论")
    print("=" * 72)
    print(f"  同位置自测 (P1)  : {a1*100:.1f}%")
    print(f"  跨位置 (P1→P2)   : {acc*100:.1f}%")
    print(f"  下降             : {drop:.1f} 点")
    print()
    if acc >= 0.6:
        print("  => 跨位置可用（>=60%）")
    elif acc >= 0.4:
        print("  => 跨位置勉强（40~60%），需要域适应")
    else:
        print("  => 跨位置失效（<40%），必须加校准或域适应")
    print("=" * 72)


if __name__ == "__main__":
    main()
