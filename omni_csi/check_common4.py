# -*- coding: utf-8 -*-
"""CPU 自检：common4 的 LODO 切分与标签过滤是否合理。"""
from omni_csi.data import load_corpora, split_lodo
from omni_csi.ontology import COMMON4_IDX, CLASSES

corpora = load_corpora(["sw", "espfi", "losnlos"])
for target in ["sw", "espfi", "losnlos"]:
    splits = split_lodo(corpora, target)
    print(f"\n=== target {target} ===")
    for n, (tr, va, te) in splits.items():
        lab = corpora[n].seg_label()
        tr4 = [s for s in tr if lab[s] in COMMON4_IDX]
        va4 = [s for s in va if lab[s] in COMMON4_IDX]
        te4 = [s for s in te if lab[s] in COMMON4_IDX]
        print(f"  {n:8s} train {len(tr):4d}->{len(tr4):3d}  val {len(va):3d}->{len(va4):2d}  test {len(te):4d}->{len(te4):3d}")
    # 检查 target test 的 common4 类别分布
    lab = corpora[target].seg_label()
    te = splits[target][2]
    from collections import Counter
    print("  target test common4:", Counter(CLASSES[lab[s]] for s in te if lab[s] in COMMON4_IDX))
