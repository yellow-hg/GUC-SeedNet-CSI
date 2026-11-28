# -*- coding: utf-8 -*-
"""OmniCSI：一个共享编码器 + 一个 10 类本体头 + 域分类头（可选）。

输入 [B, 4, 64, 200]：
  0 逐时刻子载波功率占比（去全局增益）
  1 子载波时间 z-score（去静态多径）
  2 时间差分（运动能量）
  3 有效子载波掩码
"""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from omni_csi.ontology import N_CLASS


def grl(x: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    """梯度反转层。"""
    return _GRL.apply(x, alpha)


class _GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.alpha * grad, None


class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.gn1 = nn.GroupNorm(8, cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.gn2 = nn.GroupNorm(8, cout)
        self.short = None
        if stride != 1 or cin != cout:
            self.short = nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride, bias=False),
                nn.GroupNorm(8, cout),
            )

    def forward(self, x):
        idt = x if self.short is None else self.short(x)
        h = F.gelu(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return F.gelu(h + idt)


class OmniCSI(nn.Module):
    def __init__(self, n_class: int = N_CLASS, width: int = 24,
                 emb_dim: int = 128, n_domains: int = 0, dropout: float = 0.2,
                 in_ch: int = 4):
        super().__init__()
        self.width = width
        self.emb_dim = emb_dim
        self.n_domains = n_domains
        self.in_ch = in_ch
        w = width
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, w, 3, 1, 1, bias=False),
            nn.GroupNorm(8, w), nn.GELU(),
            nn.Conv2d(w, w, 3, 1, 1, bias=False),
            nn.GroupNorm(8, w), nn.GELU(),
        )
        self.down = nn.AvgPool2d((2, 1))
        self.layer1 = nn.Sequential(ResBlock(w, w), ResBlock(w, w))
        self.layer2 = nn.Sequential(ResBlock(w, 2 * w, 2), ResBlock(2 * w, 2 * w))
        self.layer3 = nn.Sequential(ResBlock(2 * w, 4 * w, 2), ResBlock(4 * w, 4 * w))
        self.pool_avg = nn.AdaptiveAvgPool2d(1)
        self.pool_max = nn.AdaptiveMaxPool2d(1)

        # 频域分支：沿时间轴 rFFT，捕获动作节奏
        self.freq = nn.Sequential(
            nn.Conv2d(1, 16, 3, 1, 1, bias=False),
            nn.GroupNorm(8, 16), nn.GELU(),
            nn.Conv2d(16, 16, 3, 2, 1, bias=False),
            nn.GroupNorm(8, 16), nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
        )

        feat_dim = 4 * w * 2 + 16
        self.drop = nn.Dropout(dropout)
        self.embed_net = nn.Sequential(
            nn.Linear(feat_dim, 256), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, emb_dim),
        )
        self.head = nn.Linear(emb_dim, n_class)
        if n_domains > 0:
            self.domain_head = nn.Sequential(
                nn.Linear(emb_dim, 64), nn.GELU(),
                nn.Dropout(dropout), nn.Linear(64, n_domains),
            )
        else:
            self.domain_head = None

    def forward(self, x: torch.Tensor, grl_alpha: float = 1.0) -> dict:
        h = self.stem(x)
        h = self.down(h)
        h = self.layer1(h)
        h = self.layer2(h)
        h = self.layer3(h)
        f1 = torch.cat([self.pool_avg(h), self.pool_max(h)], dim=1).flatten(1)

        spec = torch.abs(torch.fft.rfft(x[:, 0], dim=2)).unsqueeze(1)
        f2 = self.freq(spec).flatten(1)

        feat = self.drop(torch.cat([f1, f2], dim=1))
        z = self.embed_net(feat)
        out = {
            "feat": feat,
            "z": z,
            "embed": F.normalize(z, dim=1),
            "logits": self.head(z),
        }
        if self.domain_head is not None:
            out["domain"] = self.domain_head(grl(z, grl_alpha))
        return out

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
