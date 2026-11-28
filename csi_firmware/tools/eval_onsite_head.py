# -*- coding: utf-8 -*-
r"""
eval_onsite_head.py —— 生成 /replay 底部所需的现场头评估证据：
  raw/replay_head_eval.json
    {protocol, n_windows, n_segments, classes, confusion (4x4), acc, fold_acc,
     three_numbers:{zero_shot, lopo_mean, few_shot}, warning}

协议：GroupKFold(5) by segment；stand→sit；仅 P03；与 build_onsite_head 同一套窗口。
"""
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, r"F:\newwork\csi_firmware\tools")
import numpy as np  # noqa: E402

import build_onsite_head as BH  # noqa: E402

HERE = r"F:\newwork\csi_firmware\tools"
OUT = os.path.join(HERE, "raw", "replay_head_eval.json")


def main():
    files = BH.list_p03(os.path.join(HERE, "raw", "capture", "20261119"))
    X, y, seg, _ = BH.load_windows(files)
    net, arch, _ck = BH.load_model(os.path.join(HERE, "raw", "seednet_final.pth"))
    E = BH.embed(net, X, "cuda")

    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    labs = sorted(set(y.tolist()))
    cls_cn = [BH.UNIFIED_CN[i] for i in labs]
    K = len(labs)
    kfold = GroupKFold(n_splits=5)
    oof = np.full(len(y), -1, np.int64)
    accs = []
    for tr, te in kfold.split(E, y, groups=seg):
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(max_iter=3000, C=1.0, n_jobs=-1))
        clf.fit(E[tr], y[tr])
        oof[te] = clf.predict(E[te])
        accs.append(float((oof[te] == y[te]).mean()))
    acc = float((oof == y).mean())

    # 5x5 混淆矩阵（含"未预测/其它"行也可，但这里输出 KxK）
    cm = np.zeros((K, K), np.int64)
    for t, p in zip(y, oof):
        cm[labs.index(int(t)), labs.index(int(p))] += 1

    # 三个数字（来自既有结果文件，避免手抄）
    md = json.load(open(os.path.join(HERE, "raw", "multidomain_results.json"),
                        encoding="utf-8"))
    p03 = next(f for f in md["folds"] if f["test_position"] == 2)
    zero = p03["methods"]["old_zero_shot"]["acc"] * 100
    # LOPO 优先取统一 5 类的新结果（E21）；没有则回退旧 9 类（18.9）
    try:
        uni = json.load(open(os.path.join(HERE, "raw", "unified_results.json"),
                             encoding="utf-8"))
        lopo_folds = [f["acc_mean"] * 100 for f in uni["A_lopo"]]
        lopo_note = ("统一 5 类 LOPO 三折均值（15.9 / 35.4 / 68.4）；"
                     "旧 9 类 18.9% 已更新")
    except Exception:
        lopo_folds = [f["methods"]["multihead_common"]["acc_mean"] * 100
                      for f in md["folds"]]
        lopo_note = "三折均值（2.0 / 17.2 / 37.3）；目标位置无标注"
    lopo_mean = float(np.mean(lopo_folds))

    out = {
        "protocol": "GroupKFold(5) by segment; stand→sit; P03 only",
        "n_windows": int(len(y)), "n_segments": int(len(set(seg.tolist()))),
        "classes": cls_cn,
        "confusion": cm.tolist(),
        "acc": acc, "fold_acc": accs,
        "per_class_total": {c: int((y == i).sum()) for i, c in enumerate(labs)},
        "three_numbers": {
            "zero_shot": {"value": round(zero, 1),
                          "note": "旧模型在 P03 上零样本（true zero-shot）"},
            "lopo_mean": {"value": round(lopo_mean, 1), "note": lopo_note},
            "few_shot": {"value": round(acc * 100, 1),
                         "note": "现场标注后 GroupKFold5（不是 LOPO）"},
        },
        "warning": ("当前数据集只有 1 名受试者、1 个位置（P03）；"
                    "run/stand 样本不足（2/4 段），相关结论不作数"),
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"acc={acc * 100:.2f}%  folds={[round(a * 100, 1) for a in accs]}")
    print(f"confusion:\n{cm}")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
