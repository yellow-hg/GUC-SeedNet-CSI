# -*- coding: utf-8 -*-
"""有界测试时自适应（TTA）与自适应阈值。

三个部件
--------
1. 特征重定心：用目标批的均值/标准差把特征映射回源域尺度（无梯度、边缘可跑）。
2. 原型自更新：高置信目标样本更新类原型，原型余弦作为额外 logits。
3. 漂移门：用 Fréchet 型统计量度量目标批与源域的偏离；超过源域校准的 q95 就
   冻结自适应（“漂得不离谱才适应”），避免负迁移。
4. 保形阈值：用无标签目标分数或少量标注校准，按用户给定的覆盖率/风险目标
   自动算拒识阈值，替代手调 tau。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from omni_csi.ontology import CLASSES, N_CLASS


def frechet_score(z: torch.Tensor, mu: torch.Tensor, sd: torch.Tensor) -> torch.Tensor:
    """对角协方差的 Fréchet 距离（逐维标准化后取 RMS），返回标量。"""
    mu_t = z.mean(0)
    sd_t = z.std(0, unbiased=False) + 1e-6
    a = ((mu_t - mu) / (sd + 1e-6)) ** 2
    b = ((sd_t - sd) / (sd + 1e-6)) ** 2
    return torch.sqrt(a.mean() + b.mean())


@dataclass
class SourceReference:
    mu: torch.Tensor
    sd: torch.Tensor
    prototypes: torch.Tensor          # [N_CLASS, D]，未出现的类为零向量
    priors: torch.Tensor = field(default_factory=lambda: torch.ones(N_CLASS) / N_CLASS)
    drift_thr: float = 1.0
    present: torch.Tensor = field(default_factory=lambda: torch.zeros(N_CLASS, dtype=torch.bool))

    @classmethod
    def from_checkpoint(cls, ckpt: dict) -> "SourceReference":
        return cls(
            mu=torch.as_tensor(ckpt["source_mu"], dtype=torch.float32),
            sd=torch.as_tensor(ckpt["source_sd"], dtype=torch.float32),
            prototypes=torch.as_tensor(ckpt["prototypes"], dtype=torch.float32),
            priors=torch.as_tensor(ckpt.get("source_priors", np.ones(N_CLASS) / N_CLASS),
                                   dtype=torch.float32),
            drift_thr=float(ckpt.get("drift_thr", 1.0)),
            present=torch.as_tensor(ckpt.get("prototypes_present", np.zeros(N_CLASS, bool))),
        )

    def to(self, device):
        self.mu = self.mu.to(device)
        self.sd = self.sd.to(device)
        self.prototypes = self.prototypes.to(device)
        self.priors = self.priors.to(device)
        self.present = self.present.to(device)
        return self


class BoundedTTA:
    def __init__(self, ref: SourceReference, recenter: bool = True,
                 proto: bool = True, gate: bool = True, alpha: float = 0.2,
                 conf: float = 0.8, min_samples: int = 3, beta: float = 0.5,
                 proto_scale: float = 10.0, prior_correct: bool = True,
                 min_class_frac: float = 0.02, device="cuda"):
        self.ref = ref.to(device)
        self.recenter = recenter
        self.proto = proto
        self.gate = gate
        self.alpha = alpha
        self.conf = conf
        self.min_samples = min_samples
        self.beta = beta
        self.proto_scale = proto_scale
        self.prior_correct = prior_correct
        self.min_class_frac = min_class_frac
        self.device = device
        self.reset()

    def reset(self):
        self.P = self.ref.prototypes.clone()
        self.drift = []
        self.gated = []

    def _recenter(self, z: torch.Tensor, active: torch.Tensor,
                  logits: torch.Tensor) -> torch.Tensor:
        if not self.prior_correct:
            mu_t = z.mean(0, keepdim=True)
            sd_t = z.std(0, unbiased=False, keepdim=True) + 1e-6
            return (z - mu_t) / sd_t * self.ref.sd + self.ref.mu

        # 用原始 logits 的软预测估计目标类先验，再按源先验重加权类均值/方差
        probs = F.softmax(logits.masked_fill(~active, -1e4), dim=1)
        w = probs.sum(0)                                  # [C]
        valid = w > max(1.0, self.min_class_frac * z.shape[0])
        if valid.sum() < 2:
            mu_t = z.mean(0, keepdim=True)
            sd_t = z.std(0, unbiased=False, keepdim=True) + 1e-6
            return (z - mu_t) / sd_t * self.ref.sd + self.ref.mu

        mu_c = (probs.t() @ z) / w[:, None].clamp(min=1e-6)          # [C,D]
        ex2 = (probs.t() @ (z * z)) / w[:, None].clamp(min=1e-6)
        var_c = (ex2 - mu_c * mu_c).clamp(min=0)
        prior = self.ref.priors * valid.float()
        if prior.sum() <= 0:
            prior = valid.float()
        prior = prior / prior.sum()
        mu_t = (prior[:, None] * mu_c).sum(0, keepdim=True)
        ex2_t = (prior[:, None] * (var_c + mu_c * mu_c)).sum(0, keepdim=True)
        sd_t = torch.sqrt((ex2_t - mu_t * mu_t).clamp(min=1e-8)) + 1e-6
        return (z - mu_t) / sd_t * self.ref.sd + self.ref.mu

    def adapt(self, z: torch.Tensor, logits: torch.Tensor, active: torch.Tensor, model):
        with torch.no_grad():
            d = frechet_score(z, self.ref.mu, self.ref.sd)
            self.drift.append(float(d))
            over = bool(d > self.ref.drift_thr)
            self.gated.append(over)
            if self.gate and over:
                return z, logits

            z2 = self._recenter(z, active, logits) if self.recenter else z
            logits2 = model.head(z2)

            if self.proto:
                probs = F.softmax(logits2.masked_fill(~active, -1e4), dim=1)
                conf, pred = probs.max(1)
                zn = F.normalize(z2, dim=1)
                for c in range(N_CLASS):
                    m = (pred == c) & (conf >= self.conf)
                    if m.sum() >= self.min_samples:
                        cur = F.normalize(self.P[c], dim=0)
                        upd = F.normalize(zn[m].mean(0), dim=0)
                        new = F.normalize((1 - self.alpha) * cur + self.alpha * upd, dim=0)
                        self.P[c] = new
                proto_logits = self.proto_scale * (zn @ F.normalize(self.P, dim=1).t())
                # 只在本数据集允许的类上叠加
                logits2 = logits2 + self.beta * proto_logits.masked_fill(~active, -1e4)
            return z2, logits2


class FixedTTA(BoundedTTA):
    """消融用：关闭漂移门或某个部件。"""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)


def conformal_tau(scores: np.ndarray, alpha: float) -> float:
    """split conformal：P(score <= tau) >= 1-alpha 的有限样本分位数。"""
    scores = np.asarray(scores, dtype=float)
    n = len(scores)
    if n == 0:
        return 1.0
    q = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(scores, q, method="higher"))


def unsupervised_tau(scores: np.ndarray, coverage: float) -> float:
    """无标签：按目标流分数分位数取阈值，使接收率约等于 coverage。"""
    scores = np.asarray(scores, dtype=float)
    if len(scores) == 0:
        return 1.0
    return float(np.quantile(scores, coverage, method="higher"))


def score_from_logits(logits: np.ndarray, allowed: list[int]) -> np.ndarray:
    L = logits.copy()
    m = np.full(L.shape[1], -1e9)
    m[allowed] = 0
    L = L + m[None, :]
    p = np.exp(L - L.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    return 1 - p.max(1), p
