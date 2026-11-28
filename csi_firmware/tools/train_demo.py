# -*- coding: utf-8 -*-
r"""
训练演示模型（幅度 + 相位特征）

用法:
    python train_demo.py --labels walk squat wave sit --session demo
    python train_demo.py            # 自动用 raw 下所有 demo_ 开头的文件
"""
import argparse
import glob
import os
import pickle
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import warnings
warnings.filterwarnings("ignore")

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (accuracy_score, f1_score, confusion_matrix,
                             classification_report)

from csi_io import load_csi_csv

CN = {"walk": "走动", "squat": "蹲下", "wave": "挥手", "sit": "坐着",
      "stand": "站立", "run": "跑步", "turn": "转身", "jump": "跳跃",
      "fastsit": "快速坐下", "fall": "跌倒", "empty": "无人"}
FS = 200.0          # 名义采样率
WIN = 2.0           # 窗口 2 秒
HOP = 1.0           # 步长 1 秒


def feats(amp, ph, fs=FS):
    """幅度 + 相位特征"""
    T, K = amp.shape
    f = []
    # ---- 幅度 ----
    f.append(float(amp.mean()))
    f.append(float(amp.std()))
    f.append(float(amp.max() - amp.min()))
    sub = amp.std(axis=0)
    f.append(float(sub.mean()))
    f.append(float(sub.max()))
    f.append(float(sub.std()))
    d = np.diff(amp, axis=0)
    de = np.sqrt(np.mean(d ** 2, axis=1))
    f.append(float(de.mean()))
    f.append(float(de.std()))
    f.append(float(de.max()))
    f.append(float(np.percentile(de, 95)))

    sig = amp.mean(axis=1) - amp.mean()
    n = len(sig)
    power = np.abs(np.fft.rfft(sig)) ** 2
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    total = power[1:].sum() + 1e-12
    for lo, hi in [(0.1, 1), (1, 2), (2, 5), (5, 10)]:
        m = (freqs >= lo) & (freqs < hi)
        f.append(float(power[m].sum() / total))
    h = T // 2
    e1 = float(np.sqrt(np.mean(np.diff(amp[:h], axis=0) ** 2)))
    e2 = float(np.sqrt(np.mean(np.diff(amp[h:], axis=0) ** 2)))
    f.append(e1)
    f.append(e2)
    f.append(e2 / (e1 + 1e-6))
    f.append(float(np.sum(np.abs(np.diff(np.sign(sig))) > 0) / n))

    # ---- 相位（关键新增）----
    if ph is not None:
        phd = np.diff(np.unwrap(ph, axis=0), axis=0)
        f.append(float(ph.std()))
        f.append(float(phd.std()))
        f.append(float(np.abs(phd).mean()))
        f.append(float(np.abs(phd).max()))
        f.append(float(np.percentile(np.abs(phd), 95)))
        # 相位随时间的变化幅度（去均值后）
        phc = ph - ph.mean(axis=0, keepdims=True)
        f.append(float(np.abs(phc).mean()))
        f.append(float(phc.std(axis=0).mean()))
        # 相位空间一致性
        if K > 1:
            c = np.corrcoef(ph.T)
            iu = np.triu_indices(K, k=1)
            cv = c[iu]
            cv = cv[np.isfinite(cv)]
            f.append(float(np.mean(cv)) if len(cv) else 0.0)
        else:
            f.append(0.0)
    else:
        f.extend([0.0] * 8)

    return f


def load_files(paths, labels_keep):
    X, y = [], []
    names = []
    for p in paths:
        base = os.path.basename(p).replace(".csv", "")
        parts = base.split("_")
        if len(parts) < 2:
            continue
        lab = parts[1]
        if lab not in labels_keep:
            continue
        try:
            ts, rssi, amp, ph = load_csi_csv(p, want_phase=True)
        except Exception as e:
            print(f"  跳过 {base}: {e}")
            continue
        if len(amp) < int(WIN * fs * 0.5):
            print(f"  跳过 {base}: 太短 ({len(amp)} 帧)")
            continue
        w = int(WIN * fs)
        h = int(HOP * fs)
        if len(amp) <= w:
            X.append(feats(amp, ph))
            y.append(lab)
            names.append(base)
        else:
            for s in range(0, len(amp) - w + 1, h):
                X.append(feats(amp[s:s + w],
                               ph[s:s + w] if ph is not None else None))
                y.append(lab)
                names.append(base)
    return np.array(X, dtype=np.float32), np.array(y), names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", nargs="+",
                    default=["walk", "squat", "wave", "sit"])
    ap.add_argument("--pattern", default="raw/demo_*.csv")
    ap.add_argument("--out", default="raw/demo_model.pkl")
    args = ap.parse_args()

    files = sorted(glob.glob(args.pattern))
    print(f"找到 {len(files)} 个文件（{args.pattern}）")
    if not files:
        print("没有数据，先采集。")
        return

    X, y, names = load_files(files, set(args.labels))
    if len(X) == 0:
        print("没有可用样本。")
        return

    labs = sorted(set(y.tolist()))
    print(f"\n样本 {len(X)} 个，特征 {X.shape[1]} 维，类别 {len(labs)} 个")
    for l in labs:
        print(f"  {l:<8} {CN.get(l,l):<6} {(y==l).sum():>4} 个样本")

    # 训练
    clf = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                 random_state=42, n_jobs=-1)
    # 交叉验证（按样本，注意同一条切出的窗口会相关，这里只做粗略估计）
    n_splits = min(5, min((y == l).sum() for l in labs))
    if n_splits >= 2:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        yp = cross_val_predict(clf, X, y, cv=skf)
        acc = accuracy_score(y, yp)
        f1 = f1_score(y, yp, average="macro")
        print(f"\n交叉验证（{n_splits} 折）")
        print(f"  准确率   : {acc*100:.2f}%")
        print(f"  macro-F1 : {f1:.4f}")
        print()
        print(classification_report(y, yp, digits=3, zero_division=0))
        print("混淆矩阵（行=真实，列=预测）:")
        cm = confusion_matrix(y, yp, labels=labs)
        print("        " + "".join(f"{CN.get(l,l):>6}" for l in labs))
        for i, l in enumerate(labs):
            print(f"  {CN.get(l,l):<6}" +
                  "".join(f"{cm[i,j]:>6}" for j in range(len(labs))))

    clf.fit(X, y)
    with open(args.out, "wb") as fh:
        pickle.dump({"model": clf, "labels": labs, "cn": CN,
                     "win": WIN, "hop": HOP, "fs": FS}, fh)
    print(f"\n模型已保存: {args.out}")
    print(f"下一步: python realtime.py --model {args.out}")


if __name__ == "__main__":
    main()
