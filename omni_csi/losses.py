# -*- coding: utf-8 -*-
"""损失函数：部分标签 CE、跨数据集 SupCon、DANN、原型中心损失。"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def masked_ce(logits: torch.Tensor, y: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
    """active: bool [B, C]，数据集没有的类不参与 softmax/梯度。"""
    logits = logits.masked_fill(~active, -1e4)
    return F.cross_entropy(logits, y)


def supcon(embed: torch.Tensor, y: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    """同一本体标签跨数据集即为正样本。"""
    z = F.normalize(embed, dim=1)
    sim = z @ z.t() / temperature
    b = z.size(0)
    eye = torch.eye(b, dtype=torch.bool, device=z.device)
    pos = (y[:, None] == y[None, :]) & ~eye
    if pos.sum() == 0:
        return z.new_zeros(())
    log_prob = sim - torch.logsumexp(sim.masked_fill(eye, -1e9), dim=1, keepdim=True)
    n_pos = pos.sum(1).clamp(min=1)
    mean_pos = (log_prob * pos).sum(1) / n_pos
    anchor = pos.any(1).float()
    return -(mean_pos * anchor).sum() / anchor.sum().clamp(min=1)


def domain_ce(domain_logits: torch.Tensor, domain: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(domain_logits, domain)


def proto_loss(embed: torch.Tensor, y: torch.Tensor, prototypes: torch.Tensor,
               active: torch.Tensor) -> torch.Tensor:
    """把嵌入拉向本类原型；prototypes [C, D] 已 L2 归一化。"""
    z = F.normalize(embed, dim=1)
    sim = z @ prototypes.t()
    logits = sim / 0.1
    return masked_ce(logits, y, active)
