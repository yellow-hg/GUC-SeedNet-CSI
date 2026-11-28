# -*- coding: utf-8 -*-
r"""
阶段 02：最小可行性验证 —— 无人 vs 走动 二分类

用法:
    python mvp_classify.py raw\A_empty.csv raw\B_walk.csv

流程:
    1. 滑窗切分（2 秒窗，1 秒步长）
    2. 每窗提取 14 维特征
    3. 按时间切分训练/测试（前 70% 训练，后 30% 测试）
    4. 随机森林分类 + 5 折交叉验证
    5. 输出混淆矩阵与指标

注意:
    本阶段只有 2 组录制，测试集来自同一录制的后半段，
    不能代表跨场景泛化能力。阶段 03 会做正式的跨会话验证。
"""
import sys
import warnings

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
rcParams["axes.unicode_minus"] = False

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             classification_report, f1_score)

WIN_SEC = 2.0      # 窗口长度（秒）
HOP_SEC = 1.0      # 步长（秒）


def load_csv(path):
    df = pd.read_csv(path)
    df = df.dropna(axis=0, how="any").reset_index(drop=True)
    ts = df.iloc[:, 1].values.astype(float)
    rssi = df.iloc[:, 2].values.astype(float)
    amp = df.iloc[:, 4:].values.astype(np.float32)
    return ts, rssi, amp


def window_features(amp, rssi, fs):
    """对一个窗口提取 14 维特征"""
    T, K = amp.shape
    feats = {}

    # --- 幅度统计 ---
    feats["amp_mean"] = float(amp.mean())
    feats["amp_std"] = float(amp.std())
    feats["amp_range"] = float(amp.max() - amp.min())

    # --- 子载波维度 ---
    sub_std = amp.std(axis=0)
    feats["sub_std_mean"] = float(sub_std.mean())
    feats["sub_std_max"] = float(sub_std.max())
    feats["sub_std_std"] = float(sub_std.std())

    # --- 时间维度（帧间变化）---
    if T > 2:
        d = np.diff(amp, axis=0)
        de = np.sqrt(np.mean(d ** 2, axis=1))
        feats["diff_energy_mean"] = float(de.mean())
        feats["diff_energy_std"] = float(de.std())
        feats["diff_energy_max"] = float(de.max())
    else:
        feats["diff_energy_mean"] = 0.0
        feats["diff_energy_std"] = 0.0
        feats["diff_energy_max"] = 0.0

    # --- RSSI ---
    feats["rssi_mean"] = float(rssi.mean())
    feats["rssi_std"] = float(rssi.std())

    # --- 频域：运动频带能量占比 ---
    sig = amp.mean(axis=1)
    sig = sig - sig.mean()
    n = len(sig)
    if n > 16:
        freqs = np.fft.rfftfreq(n, d=1.0 / fs)
        power = np.abs(np.fft.rfft(sig)) ** 2
        total = power[1:].sum()
        band = (freqs >= 0.3) & (freqs <= 5.0)
        feats["motion_ratio"] = float(power[band].sum() / total) if total > 0 else 0.0
        # 谱质心
        if total > 0:
            feats["spec_centroid"] = float((freqs[1:] * power[1:]).sum() / total)
        else:
            feats["spec_centroid"] = 0.0
        # 过零率（归一化）
        zc = np.sum(np.abs(np.diff(np.sign(sig))) > 0)
        feats["zcr"] = float(zc / n)
    else:
        feats["motion_ratio"] = 0.0
        feats["spec_centroid"] = 0.0
        feats["zcr"] = 0.0

    return feats


def build_dataset(paths_labels):
    X, y, meta = [], [], []
    for path, label in paths_labels:
        ts, rssi, amp = load_csv(path)
        fs = len(ts) / (ts[-1] - ts[0]) if ts[-1] > ts[0] else 200.0
        win = int(WIN_SEC * fs)
        hop = int(HOP_SEC * fs)
        n_win = 0
        for start in range(0, len(ts) - win + 1, hop):
            sl = slice(start, start + win)
            f = window_features(amp[sl], rssi[sl], fs)
            X.append(list(f.values()))
            y.append(label)
            meta.append((path, start))
            n_win += 1
        print(f"  {path:<28} label={label}  fs={fs:.1f}Hz  "
              f"窗口数={n_win}")
    return np.array(X, dtype=np.float32), np.array(y), meta


def main():
    p_empty = sys.argv[1] if len(sys.argv) > 1 else r"raw\A_empty.csv"
    p_walk = sys.argv[2] if len(sys.argv) > 2 else r"raw\B_walk.csv"

    print("=" * 64)
    print("阶段 02：最小可行性验证（无人 vs 走动）")
    print("=" * 64)

    print("\n[1] 构建数据集")
    X, y, meta = build_dataset([(p_empty, 0), (p_walk, 1)])
    print(f"\n  总样本 {len(y)}  正类(走动) {int(y.sum())}  负类(无人) {int((y == 0).sum())}")

    # 特征名（与 window_features 的插入顺序一致）
    feat_names = ["amp_mean", "amp_std", "amp_range",
                  "sub_std_mean", "sub_std_max", "sub_std_std",
                  "diff_energy_mean", "diff_energy_std", "diff_energy_max",
                  "rssi_mean", "rssi_std",
                  "motion_ratio", "spec_centroid", "zcr"]

    # ---------- 时间切分 ----------
    print("\n[2] 按时间切分（前 70% 训练，后 30% 测试）")
    idx_empty = np.where(y == 0)[0]
    idx_walk = np.where(y == 1)[0]
    n_e_tr = int(len(idx_empty) * 0.7)
    n_w_tr = int(len(idx_walk) * 0.7)
    tr = np.concatenate([idx_empty[:n_e_tr], idx_walk[:n_w_tr]])
    te = np.concatenate([idx_empty[n_e_tr:], idx_walk[n_w_tr:]])
    print(f"  训练集 {len(tr)} 样本（无人 {n_e_tr} / 走动 {n_w_tr}）")
    print(f"  测试集 {len(te)} 样本（无人 {len(idx_empty)-n_e_tr} / "
          f"走动 {len(idx_walk)-n_w_tr}）")

    clf = RandomForestClassifier(
        n_estimators=300, max_depth=8, class_weight="balanced",
        random_state=42, n_jobs=-1)

    clf.fit(X[tr], y[tr])
    y_pred = clf.predict(X[te])

    acc = accuracy_score(y[te], y_pred)
    f1 = f1_score(y[te], y_pred, average="macro")

    print("\n[3] 测试集结果")
    print(f"  准确率 Accuracy : {acc*100:.2f}%")
    print(f"  macro-F1        : {f1*100:.2f}%")
    print("\n" + classification_report(y[te], y_pred,
                                      target_names=["无人", "走动"],
                                      digits=3))

    cm = confusion_matrix(y[te], y_pred)
    print("  混淆矩阵:")
    print(f"              预测:无人  预测:走动")
    print(f"  真实:无人      {cm[0,0]:>6}      {cm[0,1]:>6}")
    print(f"  真实:走动      {cm[1,0]:>6}      {cm[1,1]:>6}")

    # ---------- 交叉验证 ----------
    print("\n[4] 5 折交叉验证（全样本，仅作参考）")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(clf, X, y, cv=cv, scoring="accuracy")
    print(f"  各折: {[f'{s*100:.1f}%' for s in scores]}")
    print(f"  均值: {scores.mean()*100:.2f}%  ±{scores.std()*100:.2f}%")

    # ---------- 特征重要性 ----------
    print("\n[5] 特征重要性 Top 8")
    imp = clf.feature_importances_
    order = np.argsort(imp)[::-1]
    for i in order[:8]:
        print(f"  {feat_names[i]:<20} {imp[i]:.4f}")

    # ---------- 画图 ----------
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    # 混淆矩阵
    ax = axes[0]
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["无人", "走动"]); ax.set_yticklabels(["无人", "走动"])
    ax.set_xlabel("预测"); ax.set_ylabel("真实")
    ax.set_title(f"混淆矩阵  Accuracy {acc*100:.1f}%")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black",
                    fontsize=18)

    # 特征重要性
    ax = axes[1]
    order8 = order[:8][::-1]
    ax.barh([feat_names[i] for i in order8], imp[order8], color="tab:green")
    ax.set_title("特征重要性 Top 8")
    ax.set_xlabel("重要性")
    ax.grid(alpha=0.3, axis="x")

    # 二维特征散点（最能分的两个）
    ax = axes[2]
    i1, i2 = order[0], order[1]
    for lab, color, nm in [(0, "tab:blue", "无人"), (1, "tab:red", "走动")]:
        m = y == lab
        ax.scatter(X[m, i1], X[m, i2], c=color, label=nm, alpha=0.6, s=25)
    ax.set_xlabel(feat_names[i1]); ax.set_ylabel(feat_names[i2])
    ax.set_title("最优两特征散点")
    ax.legend(); ax.grid(alpha=0.3)

    plt.suptitle("阶段02 MVP：无人 vs 走动 二分类", fontsize=14)
    plt.tight_layout()
    out = "raw/mvp_result.png"
    plt.savefig(out, dpi=140, bbox_inches="tight")
    print(f"\n[6] 结果图已保存: {out}")

    # ---------- 判定 ----------
    print("\n" + "=" * 64)
    if acc >= 0.95:
        print(f"✅ 二分类准确率 {acc*100:.1f}%，远超 90% 门槛")
        print("   → 技术路线可行性确认，可以进入正式数据集采集")
    elif acc >= 0.90:
        print(f"✅ 二分类准确率 {acc*100:.1f}%，达到 90% 门槛")
    elif acc >= 0.80:
        print(f"⚠️  准确率 {acc*100:.1f}%，可用但偏低，需检查特征或增加样本")
    else:
        print(f"❌ 准确率 {acc*100:.1f}%，不理想")
    print("=" * 64)


if __name__ == "__main__":
    main()
