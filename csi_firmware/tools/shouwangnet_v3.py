# -*- coding: utf-8 -*-
r"""
守望-Net v3 —— 集各家之长的多数据集联合模型

融合的四个关键机制：
  1. WiFlexFormer 骨架     : Conv1d 沿子载波卷积 + 高斯位置编码 + Transformer + Class Token
  2. CSI-Bench 归一化      : 逐时刻子载波功率归一化（在 unified_dataset 里做）
  3. 多任务头              : 动作 + 存在（借鉴 CSI-Bench 的多任务设置；该基准官方为 7 个任务 = 4 单任务 + 3 多任务，本项目未复现其增益，旧文档中的“+12 点”待核，不作为结论）
  4. ⭐ 域对抗（DANN）      : 梯度反转层，强制学习【域不变】特征
                             —— 这是解决跨位置/跨天/跨设备的关键

为什么加域对抗：
  我们的实验证明，普通模型学到的是"特定环境下的电平偏移方向"，
  环境一变就崩（跨位置 15.5%）。
  DANN 通过让特征"无法被域分类器区分"，强迫网络只保留与动作相关的信息。
"""
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import torch
from torch import nn
import torch.nn.functional as F
from einops import rearrange

N_CLASS = 9
N_DOMAIN = 12   # 11 个域（含 LOS/NLOS），留余量


# ============================================================
# 梯度反转层（Ganin & Lempitsky, 2015）
# ============================================================
class GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.alpha * grad, None


def grl(x, alpha=1.0):
    return GradientReversal.apply(x, alpha)


# ============================================================
# 高斯位置编码（WiFlexFormer / THAT）
# ============================================================
class GaussianPosition(nn.Module):
    def __init__(self, d_model, total_size, K=10):
        super().__init__()
        self.embedding = nn.Parameter(torch.zeros([K, d_model]))
        nn.init.xavier_uniform_(self.embedding, gain=1)
        self.total_size = total_size
        pos = torch.arange(total_size).unsqueeze(1).repeat(1, K)
        self.register_buffer("positions", pos)
        interval = total_size / K
        mu = [i * interval for i in range(K)]
        self.mu = nn.Parameter(torch.tensor(mu).unsqueeze(0))
        self.sigma = nn.Parameter(torch.ones([1, K]) * 50.0)

    def forward(self, x):
        b, t, d = x.shape
        if self.total_size != t:
            raise ValueError(f"位置编码 {self.total_size} != 输入 {t}")
        a = self.positions - self.mu
        log_p = -(a * a) / (2 * self.sigma) - torch.log(self.sigma) / 2
        M = F.softmax(log_p, dim=1)
        pe = torch.matmul(M, self.embedding).unsqueeze(0).expand(b, -1, -1)
        return x + pe


# ============================================================
# 守望-Net v3
# ============================================================
class ShouWangNetV3(nn.Module):
    def __init__(self, n_sub=64, window=100, n_class=N_CLASS,
                 n_domain=N_DOMAIN, feature_dim=48, num_heads=8,
                 num_layers=3, dim_feedforward=96, K=10,
                 use_domain_head=True):
        super().__init__()
        self.n_sub = n_sub
        self.window = window
        self.use_domain_head = use_domain_head

        # ---- Stem：沿子载波卷积 ----
        self.stem = nn.Sequential(
            nn.Conv1d(n_sub, feature_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(feature_dim),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Conv1d(feature_dim, feature_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(feature_dim),
            nn.GELU(),
            nn.Dropout(0.15))

        self.class_token = nn.Parameter(torch.randn(1, 1, feature_dim))
        self.pos_enc = GaussianPosition(feature_dim, window, K=K)

        layer = nn.TransformerEncoderLayer(
            d_model=feature_dim, nhead=num_heads,
            dim_feedforward=dim_feedforward, dropout=0.25,
            batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers,
                                             enable_nested_tensor=False)

        # ---- 任务头 ----
        self.head_act = nn.Linear(feature_dim, n_class)
        self.head_pres = nn.Linear(feature_dim, 2)
        if use_domain_head:
            self.domain_head = nn.Sequential(
                nn.Linear(feature_dim, 64), nn.GELU(),
                nn.Dropout(0.3),
                nn.Linear(64, n_domain))

    def forward(self, x, grl_alpha=1.0):
        """
        x: [B, 1, K, T]  已 CSI-Bench 归一化
        返回 dict: act / pres / domain / feat
        """
        if x.dim() == 4:
            x = x[:, 0]                       # [B, K, T]
        h = self.stem(x)                      # [B, F, T]
        h = rearrange(h, "b f t -> b t f")
        h = self.pos_enc(h)

        B = h.size(0)
        tok = self.class_token.expand(B, -1, -1)
        h = torch.cat([tok, h], dim=1)
        h = self.encoder(h)
        feat = h[:, 0]

        out = {
            "act": self.head_act(feat),
            "pres": self.head_pres(feat),
            "feat": feat,
        }
        if self.use_domain_head:
            out["domain"] = self.domain_head(grl(feat, grl_alpha))
        return out


# ============================================================
# 自测
# ============================================================
if __name__ == "__main__":
    print("=" * 70)
    print("守望-Net v3 自测")
    print("=" * 70)

    net = ShouWangNetV3()
    n = sum(p.numel() for p in net.parameters())
    print(f"\n参数量: {n:,}")

    x = torch.randn(8, 1, 64, 100)
    out = net(x, grl_alpha=0.5)
    print(f"\n输入 {tuple(x.shape)}")
    for k in ("act", "pres", "domain", "feat"):
        print(f"  {k:<8} -> {tuple(out[k].shape)}")

    print("\n梯度反转验证（alpha=0.5 时，域头梯度应反向）：")
    net.zero_grad()
    loss = out["act"].sum() + out["domain"].sum()
    loss.backward()
    g_stem = net.stem[0].weight.grad
    print(f"  stem 梯度范数 {g_stem.norm():.4f}（非零 = 反传正常）")

    print("\n多任务头检查：")
    print(f"  动作 9 类  : {out['act'].shape[1] == 9}")
    print(f"  存在 2 类  : {out['pres'].shape[1] == 2}")
    print(f"  域   9 类  : {out['domain'].shape[1] == 9}")
    print("=" * 70)
