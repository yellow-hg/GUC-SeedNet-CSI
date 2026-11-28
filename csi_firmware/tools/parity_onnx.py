# -*- coding: utf-8 -*-
"""ONNX vs Torch 精度对拍 + 延迟基准（部署前必跑）

修复记录（2026-11-14 审计后）：
  原版有三处错误，导致脚本必然报错且从不产出证据：
    1. sess.run(["act"], ...)          —— 导出名是 act_prob / embed
    2. 对 ONNX 输出又做了一次 softmax  —— 导出时温度已折入，二次 softmax 会改变分布
    3. 结果只 print，不落盘             —— 无法作为"已验证"的证据

本版：输出名对齐 export_onnx.py、不做二次 softmax、结果写 raw/onnx_parity.json、
FAIL 时退出码 1（可进 CI）。
"""
import os
import sys
import json
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import onnxruntime as ort

from seed_core_shim import load_any

PTH = os.path.join("raw", "seednet_final.pth")
ONNX = os.path.join("raw", "seednet_final.onnx")
EXT = ONNX + ".data"
RESULT = os.path.join("raw", "onnx_parity.json")

TOL_ACT = 1e-3
TOL_EMB = 1e-3


def make_probe(seed=7):
    """构造一个量级接近真实归一化窗的探针输入 [1,1,64,200]"""
    rng = np.random.default_rng(seed)
    x = np.abs(rng.normal(0, 0.02, (1, 1, 64, 200))
               + 6.5 ** 2 / 64 / 200 * 64).astype(np.float32)
    x = x / x.sum(axis=(2, 3), keepdims=True) * (200 * 64)
    return x


def main():
    out = {"time": time.strftime("%Y-%m-%d %H:%M:%S"),
           "pth": PTH, "onnx": ONNX, "tol": {"act": TOL_ACT, "embed": TOL_EMB}}
    fail = []

    # ---- 0. 产物完整性 ----
    for p in (PTH, ONNX):
        if not os.path.exists(p):
            fail.append(f"缺失产物 {p}")
    if fail:
        out["ok"] = False
        out["fail"] = fail
        _dump(out)
        print("FAIL: " + "; ".join(fail))
        return 1

    out["sizes_kb"] = {"pth": round(os.path.getsize(PTH) / 1024, 1),
                       "onnx": round(os.path.getsize(ONNX) / 1024, 1),
                       "onnx_data": round(os.path.getsize(EXT) / 1024, 1)
                       if os.path.exists(EXT) else None}
    # 外部数据权重：单独拷 .onnx 会加载失败，这里显式记录
    out["needs_external_data"] = os.path.exists(EXT)

    # ---- 1. 载入 ----
    try:
        net, T = load_any(PTH, "cpu")
        net.eval()
        out["arch"] = getattr(net, "arch", None)
        out["temperature"] = float(T)
    except Exception as e:
        out["ok"] = False
        out["fail"] = [f"torch 载入失败: {type(e).__name__}: {e}"]
        _dump(out)
        print("FAIL: torch 载入失败", e)
        return 1

    try:
        sess = ort.InferenceSession(ONNX, providers=["CPUExecutionProvider"])
        names = [o.name for o in sess.get_outputs()]
        out["output_names"] = names
    except Exception as e:
        out["ok"] = False
        out["fail"] = [f"ONNX 加载失败: {type(e).__name__}: {e}"]
        _dump(out)
        print("FAIL: ONNX 加载失败（若报 external data 相关，说明缺 .onnx.data）", e)
        return 1

    if names != ["act_prob", "embed"]:
        fail.append(f"输出名不符: {names} != ['act_prob','embed']")

    # ---- 2. 对拍 ----
    x = make_probe()
    with torch.no_grad():
        o = net(torch.from_numpy(x))
        # 与 export_onnx.ExportWrap 完全一致：温度折入 softmax，不做二次 softmax
        act_t = torch.softmax(o["act"] / T, 1).numpy()
        emb_t = o["embed"].numpy()

    act_o, emb_o = sess.run(["act_prob", "embed"], {"csi": x})

    d_act = float(np.abs(act_t - act_o).max())
    d_emb = float(np.abs(emb_t - emb_o).max())
    agree = int(act_t.argmax()) == int(act_o.argmax())
    out.update({"act_max_abs_diff": d_act, "embed_max_abs_diff": d_emb,
                "argmax_agree": agree,
                "pred_torch": int(act_t.argmax()),
                "pred_onnx": int(act_o.argmax()),
                "prob_torch": [round(float(v), 6) for v in act_t[0]],
                "prob_onnx": [round(float(v), 6) for v in act_o[0]]})

    if d_act >= TOL_ACT:
        fail.append(f"act 差 {d_act:.2e} >= {TOL_ACT}")
    if d_emb >= TOL_EMB:
        fail.append(f"embed 差 {d_emb:.2e} >= {TOL_EMB}")
    if not agree:
        fail.append("argmax 不一致")

    # ---- 3. 延迟 ----
    lat = []
    xg = np.tile(x, (32, 1, 1, 1)).astype(np.float32)
    batch_ok = True
    try:
        for _ in range(30):
            t0 = time.time()
            sess.run(None, {"csi": xg})
            lat.append((time.time() - t0) * 1000 / 32)
    except Exception as e:
        # 模型导出时若固定了 batch=1，这里会 InvalidArgument；降级为逐窗计时
        batch_ok = False
        out["batch_note"] = f"批量推理不可用（{type(e).__name__}），已降级为逐窗"
        lat = []
        for _ in range(30):
            t0 = time.time()
            sess.run(None, {"csi": x})
            lat.append((time.time() - t0) * 1000)
    out["dynamic_batch"] = batch_ok
    out["latency_ms_per_window_cpu_batch32" if batch_ok
        else "latency_ms_per_window_cpu_batch1"] = round(float(np.mean(lat)), 2)

    out["ok"] = not fail
    out["fail"] = fail
    _dump(out)

    print(f"act   最大绝对差: {d_act:.2e}   (容差 {TOL_ACT})")
    print(f"embed 最大绝对差: {d_emb:.2e}   (容差 {TOL_EMB})")
    print(f"argmax 一致: {agree}   输出名: {names}")
    print(f"外部数据文件必需: {out['needs_external_data']}  "
          f"({out['sizes_kb']['onnx']} KB + {out['sizes_kb']['onnx_data']} KB)")
    print(f"CPU 延迟: {out['latency_ms_per_window_cpu_batch32']} ms/窗（批 32 摊销）")
    print(f"结果已写入 {RESULT}")
    print("PASS" if out["ok"] else "FAIL: " + "; ".join(fail))
    return 0 if out["ok"] else 1


def _dump(out):
    os.makedirs(os.path.dirname(RESULT), exist_ok=True)
    with open(RESULT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    sys.exit(main())
