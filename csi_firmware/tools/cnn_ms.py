# -*- coding: utf-8 -*-
r"""
MS-CNN —— 多尺度并行卷积模型（单模型内实现集成效果）

设计思想：
    集成之所以强，是因为不同模型关注不同尺度的特征
    → 把"多尺度"直接做进一个网络里，用注意力自动融合

架构：
    ┌─ 3×3 分支    （捕捉细节纹理）
    ├─ 5×5 分支    （中等结构）
    ├─ 7×7 分支    （大尺度模式）
    └─ 空洞3×3(r=2)（长程依赖，不增加参数）
         ↓ 拼接
      SE 注意力（学出每个分支的权重 ≈ 自动投票）
         ↓
      ResBlock 深化
         ↓
      全局池化 ──┬── 分类头
                 ├── 粗类头
                 ├── 存在头
                 ├── 域对抗头
                 └── CSI 重建头（自监督）
      +
      频域分支（FFT 沿时间轴，捕捉运动周期）

额外增强：
    · 每个分支内部 2 层卷积 → 更强表达
    · 分支输出归一化后再融合 → 防止某个分支主导
"""
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import torch
from torch import nn
import torch.nn.functional as F

N_CLASS = 9
N_COARSE = 3
N_PRES = 2
N_DOMAIN = 12


class SEBlock(nn.Module):
    """通道注意力：学出每个通道的重要性"""
    def __init__(self, ch, r=4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(ch, max(4, ch // r)),
            nn.GELU(),
            nn.Linear(max(4, ch // r), ch),
            nn.Sigmoid())

    def forward(self, x):
        return x * self.fc(x).view(x.size(0), -1, 1, 1)


class Branch(nn.Module):
    """单个卷积分支（2 层卷积）"""
    def __init__(self, cin, cout, k, dilation=1):
        super().__init__()
        pad = dilation * (k - 1) // 2
        self.conv = nn.Sequential(
            nn.Conv2d(cin, cout, k, 1, pad, dilation=dilation, bias=False),
            nn.BatchNorm2d(cout), nn.GELU(),
            nn.Conv2d(cout, cout, k, 1, pad, dilation=dilation, bias=False),
            nn.BatchNorm2d(cout), nn.GELU())

    def forward(self, x):
        return self.conv(x)


class MultiScaleFusion(nn.Module):
    """
    四分支并行 + 注意力融合
    → 在一个模型内实现"4 个专家投票"
    """
    def __init__(self, cin, cout, nbranch=4):
        super().__init__()
        self.branches = nn.ModuleList([
            Branch(cin, cout, 3),
            Branch(cin, cout, 5),
            Branch(cin, cout, 7),
            Branch(cin, cout, 3, dilation=2),
        ])
        total = cout * nbranch
        # 1×1 融合
        self.fuse = nn.Sequential(
            nn.Conv2d(total, cout, 1, bias=False),
            nn.BatchNorm2d(cout), nn.GELU())
        # 分支注意力（学出每个分支的权重 = 自动投票）
        self.attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(total, nbranch), nn.Softmax(dim=1))
        self.se = SEBlock(cout)

    def forward(self, x):
        outs = [b(x) for b in self.branches]
        cat = torch.cat(outs, dim=1)
        w = self.attn(cat).view(-1, len(outs), 1, 1, 1)
        stacked = torch.stack(outs, dim=1)          # [B, nb, C, H, W]
        mixed = (stacked * w).sum(dim=1)            # 加权融合
        h = self.fuse(cat) + mixed                  # 融合支路 + 加权支路
        return self.se(h), w


class ResBlock2D(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.short = None
        if stride != 1 or cin != cout:
            self.short = nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride, bias=False),
                nn.BatchNorm2d(cout))

    def forward(self, x):
        i = x if self.short is None else self.short(x)
        h = F.gelu(self.b1(self.c1(x)))
        h = self.b2(self.c2(h))
        return F.gelu(h + i)


class MSCNN(nn.Module):
    """多尺度并行卷积网络（单模型集成）"""
    def __init__(self, n_sub=64, window=200, n_class=N_CLASS,
                 n_coarse=N_COARSE, n_pres=N_PRES, n_domain=N_DOMAIN,
                 width=16, use_domain_head=True, use_recon=True):
        super().__init__()
        self.n_sub = n_sub
        self.window = window
        self.use_domain_head = use_domain_head
        self.use_recon = use_recon

        # 轻量 stem
        self.stem = nn.Sequential(
            nn.Conv2d(1, width, 3, 1, 1, bias=False),
            nn.BatchNorm2d(width), nn.GELU())

        # 时间轴 2 倍降采样
        self.down = nn.AvgPool2d((2, 1))

        # ★ 核心：多尺度并行融合
        self.ms = MultiScaleFusion(width, width)

        # 深化
        self.layer1 = nn.Sequential(ResBlock2D(width, width),
                                    ResBlock2D(width, width))
        self.layer2 = nn.Sequential(ResBlock2D(width, width * 2, 2),
                                    ResBlock2D(width * 2, width * 2))
        self.layer3 = nn.Sequential(ResBlock2D(width * 2, width * 4, 2),
                                    ResBlock2D(width * 4, width * 4))

        self.pool = nn.AdaptiveAvgPool2d(1)
        feat_dim = width * 4

        # 频域分支
        self.freq_conv = nn.Sequential(
            nn.Conv2d(1, 16, 3, 1, 1, bias=False),
            nn.BatchNorm2d(16), nn.GELU(),
            nn.Conv2d(16, 16, 3, 2, 1, bias=False),
            nn.BatchNorm2d(16), nn.GELU(),
            nn.AdaptiveAvgPool2d(1))
        feat_dim += 16

        self.dropout = nn.Dropout(0.3)

        # 任务头
        self.head_act = nn.Linear(feat_dim, n_class)
        self.head_coarse = nn.Linear(feat_dim, n_coarse)
        self.head_pres = nn.Linear(feat_dim, n_pres)
        if use_domain_head:
            self.domain_head = nn.Sequential(
                nn.Linear(feat_dim, 64), nn.GELU(),
                nn.Dropout(0.3), nn.Linear(64, n_domain))
        if use_recon:
            self.recon_head = nn.Sequential(
                nn.Linear(feat_dim, 128), nn.GELU(),
                nn.Linear(128, n_sub))

        self.last_branch_w = None

    def forward(self, x, grl_alpha=1.0):
        if x.dim() == 4:
            xin = x[:, 0]
        else:
            xin = x
        img = xin.permute(0, 2, 1).unsqueeze(1)   # [B,1,T,K]
        target_prof = xin.mean(dim=2)

        h = self.stem(img)
        h = self.down(h)
        h, bw = self.ms(h)
        self.last_branch_w = bw
        h = self.layer1(h)
        h = self.layer2(h)
        h = self.layer3(h)
        f1 = self.pool(h).flatten(1)

        spec = torch.abs(torch.fft.rfft(xin, dim=2)).unsqueeze(1)
        f2 = self.freq_conv(spec).flatten(1)

        feat = self.dropout(torch.cat([f1, f2], dim=1))

        out = {
            "act": self.head_act(feat),
            "coarse": self.head_coarse(feat),
            "pres": self.head_pres(feat),
            "feat": feat,
        }
        if self.use_domain_head:
            from shouwangnet_v3 import grl
            out["domain"] = self.domain_head(grl(feat, grl_alpha))
        if self.use_recon:
            out["recon"] = self.recon_head(feat)
            out["recon_target"] = target_prof
        return out

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


if __name__ == "__main__":
    import time
    torch.set_num_threads(14)

    print("=" * 76)
    print("MS-CNN 多尺度并行卷积模型 自测")
    print("=" * 76)

    net = MSCNN()
    print(f"\n参数量: {net.n_params():,}")

    x = torch.randn(4, 1, 64, 200)
    out = net(x, grl_alpha=0.5)
    print(f"\n输入 {tuple(x.shape)}")
    for k in ("act", "coarse", "pres", "domain", "recon", "feat"):
        if k in out:
            print(f"  {k:<8} -> {tuple(out[k].shape)}")

    print(f"\n分支注意力权重（第 1 个样本）: "
          f"{[round(float(v),3) for v in net.last_branch_w[0]]}")
    print("  （3×3 / 5×5 / 7×7 / 空洞，权重自动学出来）")

    ok = (out["act"].shape[1] == N_CLASS and
          out["coarse"].shape[1] == N_COARSE and
          out["pres"].shape[1] == N_PRES and
          out["domain"].shape[1] == N_DOMAIN)
    print(f"\n任务头验证: {'✅ 全部正确' if ok else '❌ 有误'}")

    # 速度测试（含反向）
    net.train()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    xb = torch.randn(32, 1, 64, 200)
    yb = torch.randint(0, N_CLASS, (32,))
    t0 = time.time()
    for _ in range(3):
        o = net(xb)
        loss = F.cross_entropy(o["act"], yb)
        opt.zero_grad(); loss.backward(); opt.step()
    dt = (time.time() - t0) / 3
    print(f"\n训练速度: 单批 {dt*1000:.0f} ms")
    print(f"  预计 1 轮（609 批）≈ {dt*609:.0f} 秒")
    print("=" * 76)
