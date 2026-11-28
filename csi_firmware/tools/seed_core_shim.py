# -*- coding: utf-8 -*-
"""按 checkpoint 的 arch 字段自动构建网络（ensemble/评测脚本共用）"""
import torch


def load_any(path: str, dev: str):
    from cnn_model import CSICNN
    from seednet_model import SeedNet
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    arch = ckpt.get("arch", "cnn")
    T = float(ckpt.get("temperature", 1.0))
    st = ckpt["state"]
    key = next((k for k in st if k.endswith("domain_head.3.weight")), None)
    n_domain = int(st[key].shape[0]) if key is not None else 12
    base = dict(n_sub=int(ckpt.get("n_sub", 64)),
                window=int(ckpt.get("win", 200)), n_class=9)
    if arch == "seednet":
        net = SeedNet(n_coarse=3, n_domain=n_domain, **base)
        net.load_state_dict(st, strict=False)
    elif arch == "riseednet":
        from riseednet_model import RuSeedNet
        net = RuSeedNet(n_coarse=3, n_domain=n_domain, **base)
        net.load_state_dict(st, strict=False)
    else:
        net = CSICNN(n_coarse=3, n_domain=n_domain, **base)
        net.load_state_dict(st, strict=False)
    net.to(dev).eval()
    net.arch = arch
    return net, T
