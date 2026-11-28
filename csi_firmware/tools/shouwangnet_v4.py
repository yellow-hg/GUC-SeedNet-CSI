# -*- coding: utf-8 -*-
r"""
守望-Net v4 —— 多任务联合强化版

五个任务头（借鉴 CSI-Bench 的多任务设置；其官方为 7 个任务 = 4 单任务 + 3 多任务，旧文档引用的 “+12.4 点” 未核实，不作为结论）：
    ① 动作识别    9 类   —— 主任务
    ② 存在检测    2 类   —— 强化空房间辨识
    ③ 粗动作分层  3 类   —— 静止 / 运动 / 跌倒风险（分层分解）
    ④ CSI 剖面重建 回归  —— 自监督，强迫特征保留信号结构
    ⑤ 域对抗      8 域   —— DANN，学域不变特征

架构升级：
    · 4 层 Transformer（原 3 层）
    · 特征维 64（原 48）
    · 约 15 万参数（原 7.8 万）

损失加权：Kendall et al. 2018 不确定性加权
    各任务权重由网络自己学，不用手调
"""
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import torch
from torch import nn
import torch.nn.functional as F
from einops import rearrange

N_CLASS = 9        # empty/walk/run/turn/jump/wave/squat/fall/sit
N_COARSE = 3       # 静止(0) / 运动(1) / 跌倒风险(2)
N_PRES = 2
N_DOMAIN = 12   # 11 个域（含 LOS/NLOS），留余量

# 9 类 → 3 粗类 的映射
COARSE_MAP = {
    0: 0,          # empty   → 静止
    1: 1, 2: 1, 3: 1, 4: 1, 5: 1, 6: 1,   # 各类动作 → 运动
    7: 2,          # fall    → 跌倒风险
    8: 0,          # sit     → 静止
    9: 0,          # lie     → 静止（躺下）
}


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


class ShouWangNetV4(nn.Module):
    """
    五任务多任务网络
    """
    def __init__(self, n_sub=64, window=200, n_class=N_CLASS,
                 n_coarse=N_COARSE, n_pres=N_PRES, n_domain=N_DOMAIN,
                 feature_dim=64, num_heads=8, num_layers=4,
                 dim_feedforward=128, K=10, use_domain_head=True,
                 use_recon=True):
        super().__init__()
        self.n_sub = n_sub
        self.window = window
        self.use_domain_head = use_domain_head
        self.use_recon = use_recon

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

        # ---- 五个任务头 ----
        self.head_act = nn.Linear(feature_dim, n_class)
        self.head_coarse = nn.Linear(feature_dim, n_coarse)
        self.head_pres = nn.Linear(feature_dim, n_pres)
        if use_domain_head:
            self.domain_head = nn.Sequential(
                nn.Linear(feature_dim, 64), nn.GELU(),
                nn.Dropout(0.3), nn.Linear(64, n_domain))
        if use_recon:
            # 从 class token 重建 CSI 子载波剖面（自监督）
            self.recon_head = nn.Sequential(
                nn.Linear(feature_dim, 128), nn.GELU(),
                nn.Linear(128, n_sub))

    def forward(self, x, grl_alpha=1.0):
        """
        x: [B, 1, K, T]  已 CSI-Bench 归一化（每时刻子载波和=1）
        返回 dict
        """
        if x.dim() == 4:
            xin = x[:, 0]                      # [B, K, T]
        else:
            xin = x
        # 目标剖面：时间平均后的子载波分布
        target_prof = xin.mean(dim=2)          # [B, K]

        h = self.stem(xin)                     # [B, F, T]
        h = rearrange(h, "b f t -> b t f")
        h = self.pos_enc(h)

        B = h.size(0)
        tok = self.class_token.expand(B, -1, -1)
        h = torch.cat([tok, h], dim=1)
        h = self.encoder(h)
        feat = h[:, 0]

        out = {
            "act": self.head_act(feat),
            "coarse": self.head_coarse(feat),
            "pres": self.head_pres(feat),
            "feat": feat,
        }
        if self.use_domain_head:
            out["domain"] = self.domain_head(grl(feat, grl_alpha))
        if self.use_recon:
            out["recon"] = self.recon_head(feat)
            out["recon_target"] = target_prof
        return out

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


# ============================================================
# 不确定性损失加权（Kendall et al., CVPR 2018）
# ============================================================
class UncertaintyWeighting(nn.Module):
    """
    L = Σ_i [ exp(-s_i) * L_i + s_i ]
    s_i 可学习，网络自动平衡各任务
    """
    def __init__(self, n_tasks):
        super().__init__()
        self.log_sigma = nn.Parameter(torch.zeros(n_tasks))

    def forward(self, losses):
        total = 0.0
        for i, L in enumerate(losses):
            s = self.log_sigma[i]
            total = total + torch.exp(-s) * L + s
        return total


if __name__ == "__main__":
    print("=" * 72)
    print("守望-Net v4 自测（五任务）")
    print("=" * 72)

    net = ShouWangNetV4()
    n = net.n_params()
    print(f"\n参数量: {n:,}  （v3 是 78,104）")

    x = torch.randn(4, 1, 64, 200)
    out = net(x, grl_alpha=0.5)
    print(f"\n输入 {tuple(x.shape)}")
    for k in ("act", "coarse", "pres", "domain", "recon", "feat"):
        if k in out:
            print(f"  {k:<8} -> {tuple(out[k].shape)}")
    print(f"  recon_target -> {tuple(out['recon_target'].shape)}")

    print("\n任务头验证：")
    print(f"  动作 9 类    : {out['act'].shape[1] == 9}")
    print(f"  粗类 3 类    : {out['coarse'].shape[1] == 3}")
    print(f"  存在 2 类    : {out['pres'].shape[1] == 2}")
    print(f"  域   9 类    : {out['domain'].shape[1] == 9}")
    print(f"  重建 {64} 维 : {out['recon'].shape[1] == 64}")

    uw = UncertaintyWeighting(4)
    ls = [torch.tensor(1.0), torch.tensor(0.5),
          torch.tensor(0.3), torch.tensor(0.8)]
    print(f"\n不确定性加权: {float(uw(ls)):.4f}（初始 s=0 时等于损失和）")
    print("=" * 72)
