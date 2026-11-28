# -*- coding: utf-8 -*-
"""不重训，只刷新 checkpoint 里的源域统计/原型/漂移门限（修复 raw-z 统计口径）。"""
import argparse
import torch

from omni_csi.data import load_corpora
from omni_csi.model import OmniCSI
from omni_csi.train import compute_reference


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    a = ck["args"]
    names = ck["names"]["train"]
    model = OmniCSI(width=a["width"], n_domains=len(names) if a.get("dann", 1) else 0,
                    in_ch=a.get("channels", 4))
    model.load_state_dict(ck["state_dict"])
    model.to(dev).eval()
    corpora = load_corpora(names)
    train = {n: ck["splits"][n][0] for n in names}
    val = {n: ck["splits"][n][1] for n in names}
    ref = compute_reference(model, corpora, train, val, None, names, dev)
    ck.update(ref)
    torch.save(ck, args.ckpt)
    print("drift_thr", ref["drift_thr"], "q99", ref["drift_thr_q99"])
    print("source scores", [round(x, 3) for x in ref["drift_scores_source"]])


if __name__ == "__main__":
    main()
