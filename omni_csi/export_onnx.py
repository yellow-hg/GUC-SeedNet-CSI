# -*- coding: utf-8 -*-
"""导出 OmniCSI 到 ONNX，并用 onnxruntime 做 CPU 延迟/一致性检查。"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import onnxruntime as ort

from omni_csi.run_eval import load_model

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


class ExportWrapper(torch.nn.Module):
    """ONNX 只导出 logits + embed，避免 dict 输出命名错位。"""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        out = self.model(x)
        return out["logits"], out["embed"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="results/onnx/omnicsi.onnx")
    args = ap.parse_args()

    model, ckpt = load_model(args.ckpt, "cpu")
    model.eval()
    wrapped = ExportWrapper(model).eval()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    dummy = torch.randn(1, getattr(model, "in_ch", 4), 64, 200)
    torch.onnx.export(
        wrapped, dummy, args.out,
        input_names=["csi"], output_names=["logits", "embed"],
        opset_version=18, do_constant_folding=True, dynamo=True,
    )
    size = os.path.getsize(args.out)
    sess = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
    x = dummy.numpy()
    outs = sess.run(None, {"csi": x})
    names = [o.name for o in sess.get_outputs()]
    print("onnx outputs:", [(n, tuple(o.shape)) for n, o in zip(names, outs)])
    logits_np = None
    embed_np = None
    for n, o in zip(names, outs):
        if o.ndim >= 2 and o.shape[-1] == 10:
            logits_np = o
        if o.ndim >= 2 and o.shape[-1] == 128:
            embed_np = o
    if logits_np is None:
        logits_np = outs[-1]
    if embed_np is None:
        embed_np = outs[-2]
    with torch.no_grad():
        ref = model(dummy)
    logit_err = float(np.max(np.abs(logits_np - ref["logits"].numpy())))
    emb_err = float(np.max(np.abs(embed_np - ref["embed"].numpy())))

    # CPU latency
    lat = []
    for _ in range(50):
        t0 = time.perf_counter()
        sess.run(None, {"csi": x})
        lat.append((time.perf_counter() - t0) * 1000)
    lat = np.asarray(lat)
    res = {"onnx": args.out, "size_bytes": size, "size_kb": round(size / 1024, 1),
           "logit_max_abs_err": logit_err, "embed_max_abs_err": emb_err,
           "cpu_latency_ms_median": float(np.median(lat)),
           "cpu_latency_ms_p95": float(np.percentile(lat, 95)),
           "cpu_windows_per_s": float(1000.0 / np.median(lat))}
    out_json = os.path.splitext(args.out)[0] + ".json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
