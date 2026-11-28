# -*- coding: utf-8 -*-
"""SeedNet → ONNX 导出 + 对拍 + 延迟基准（一步完成）"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
from torch import nn
from seed_core_shim import load_any

OUT = os.path.join("raw", "seednet_final.onnx")
DEV = "cpu"


class ExportWrap(nn.Module):
    """只暴露两个输出：softmax 概率（温度已折入）+ 128 维嵌入"""
    def __init__(self, net, T):
        super().__init__()
        self.net, self.T = net, T

    def forward(self, csi):                       # csi: [B,1,64,200]
        out = self.net(csi)
        act = torch.softmax(out["act"] / self.T, 1)
        return act, out["embed"]


def main():
    net, T = load_any(os.path.join("raw", "seednet_final.pth"), DEV)
    net.eval()
    wrap = ExportWrap(net.eval(), T).eval()

    dummy = torch.randn(1, 1, 64, 200)
    torch.onnx.export(
        wrap, dummy, OUT,
        input_names=["csi"], output_names=["act_prob", "embed"],
        # 动态 batch：否则导出后只能用 batch=1，批推理与延迟基准都会失败
        dynamic_axes={"csi": {0: "batch"},
                      "act_prob": {0: "batch"},
                      "embed": {0: "batch"}},
        opset_version=18, do_constant_folding=True)
    print(f"✅ 导出 {OUT}  {os.path.getsize(OUT)/1024:.0f} KB")

    import onnx
    m = onnx.load(OUT)
    onnx.checker.check_model(m)
    print("ONNX checker: OK")

    # ---- 对拍 ----
    import onnxruntime as ort
    sess = ort.InferenceSession(OUT, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(7)
    x = np.abs(rng.normal(0, 0.02, (1, 1, 64, 200))
               + 6.5 ** 2 / 64 / 200 * 64).astype(np.float32)
    x = x / x.sum(axis=(2, 3), keepdims=True) * (200 * 64)

    with torch.no_grad():
        o = wrap(torch.from_numpy(x))
        act_t = o[0].numpy(); emb_t = o[1].numpy()
    act_o, emb_o = sess.run(["act_prob", "embed"], {"csi": x})

    d_act = np.abs(act_t - act_o).max()
    d_emb = np.abs(emb_t - emb_o).max()
    agree = int(act_t.argmax()) == int(act_o.argmax())
    print(f"对拍: act 最大差 {d_act:.2e} | embed 最大差 {d_emb:.2e} | "
          f"argmax 一致 {agree}")

    lat = []
    xg = np.tile(x, (32, 1, 1, 1)).astype(np.float32)
    for _ in range(30):
        t0 = time.time(); sess.run(None, {"csi": xg})
        lat.append((time.time() - t0) * 1000 / 32)
    print(f"CPU 延迟: {np.mean(lat):.1f} ms/窗（批 32 摊销）")
    print("PASS" if (d_act < 1e-3 and d_emb < 1e-3 and agree) else "FAIL")


if __name__ == "__main__":
    main()
