#!/usr/bin/env python3
"""重算 P1 表 III（跨房间零样本窗口级混淆），修正"判对数全 0"的导出错误。"""
import glob, json, os, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

sys.path.insert(0, r"F:\newwork\csi_firmware\tools")
sys.path.insert(0, r"F:\newwork\watchman_seed")

RAW = Path(r"F:\newwork\csi_firmware\tools\raw")
CACHE = RAW / "_paper_emb_cache.npz"
CLASS4 = ["empty", "walk", "run", "sit"]
P03_MAP = {"empty": "empty", "walk": "walk", "run": "run", "sit": "sit", "stand": "sit"}


def main():
    z = np.load(str(CACHE), allow_pickle=True)
    emb, y, seg = z["emb"], z["y"], z["seg"]
    p03 = np.array([s.startswith("P03|") for s in seg])
    # P1/P2 训练 → P03 测试
    tr = ~p03
    te = p03
    old = np.array([s.startswith(("P1|", "P2|")) for s in seg])
    tr = old
    classes = sorted(set(y[tr]))

    from sklearn.linear_model import LogisticRegression
    mu, sd = emb[tr].mean(0), emb[tr].std(0) + 1e-8
    clf = LogisticRegression(max_iter=2000, C=1.0).fit((emb[tr] - mu) / sd, y[tr])
    P = clf.predict_proba((emb[te] - mu) / sd)
    classes = list(clf.classes_)
    pred = [classes[int(i)] for i in np.argmax(P, 1)]
    truth = list(y[te])

    print("P03 窗数:", len(pred))
    print("预测分布:", dict(Counter(pred)))
    print("真值分布:", dict(Counter(truth)))

    # 逐类统计
    rows = []
    total_correct = 0
    for c in sorted(set(truth), key=lambda x: -sum(1 for t in truth if t == x)):
        idx = [i for i, t in enumerate(truth) if t == c]
        n = len(idx)
        correct = sum(1 for i in idx if pred[i] == c)
        total_correct += correct
        conf = Counter(pred[i] for i in idx if pred[i] != c).most_common(2)
        conf_s = ", ".join(f"{k} ({v})" for k, v in conf) if conf else "—"
        rows.append(dict(cls=c, windows=n, correct=correct, confusion=conf_s))
        print(f"  {c:<6} n={n:>3} correct={correct:>3} 主要误判: {conf_s}")

    acc = total_correct / len(pred)
    print(f"\n  窗级准确率 {acc*100:.2f}%  合计判对 {total_correct}/{len(pred)}")

    out = {"n_windows": len(pred), "rows": rows,
           "total_correct": total_correct,
           "window_acc": round(acc, 4),
           "pred_distribution": dict(Counter(pred))}
    (RAW / "table3_confusion.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n已写 raw/table3_confusion.json")


if __name__ == "__main__":
    main()
