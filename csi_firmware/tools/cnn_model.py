# -*- coding: utf-8 -*-
r"""
CSI-CNN —— 把 CSI 当图像做 2D 卷积

核心思想：
    CSI 幅度矩阵 [T帧, K子载波] 本质是一张时间-频率图像
    人的动作会在图上留下特定的纹理模式
    2D 卷积擅长检测这类局部纹理

架构（类 ResNet 小模型）：
    [B,1,200,64]
      ↓ Conv(1→24) + BN + GELU ×2
      ↓ MaxPool → [B,24,100,32]
      ↓ ResBlock(24→48) ×2
      ↓ MaxPool → [B,48,50,16]
      ↓ ResBlock(48→96) ×2
      ↓ MaxPool → [B,96,25,8]
      ↓ 自适应平均池化 → [B,96]
      ↓ 分类头 → 9 类

额外设计：
    · 频域分支：对时间轴做 FFT，捕获运动周期性（走路 vs 跌倒的节奏不同）
    · 自监督头：掩码重建，用于预训练
"""
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import torch
from torch import nn
import torch.nn.functional as F

N_CLASS = 9
N_COARSE = 3
N_DOMAIN = 12   # 11 个域（含 LOS/NLOS），留余量


class ResBlock2D(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.short = None
        if stride != 1 or cin != cout:
            self.short = nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride, bias=False),
                nn.BatchNorm2d(cout))

    def forward(self, x):
        idt = x if self.short is None else self.short(x)
        h = F.gelu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return F.gelu(h + idt)


class CSICNN(nn.Module):
    """
    CSI 图像分类网络 + 频域分支 + 自监督头
    """
    def __init__(self, n_sub=64, window=200, n_class=N_CLASS,
                 n_coarse=N_COARSE, n_pres=2, n_domain=N_DOMAIN,
                 width=16, use_domain_head=True, use_recon=True):
        super().__init__()
        self.n_sub = n_sub
        self.window = window
        self.use_domain_head = use_domain_head
        self.use_recon = use_recon

        # ---- 空域（时间-频率）分支 ----
        self.stem = nn.Sequential(
            nn.Conv2d(1, width, 3, 1, 1, bias=False),
            nn.BatchNorm2d(width), nn.GELU(),
            nn.Conv2d(width, width, 3, 1, 1, bias=False),
            nn.BatchNorm2d(width), nn.GELU())

        # 时间轴降采样 2 倍（200→100），算力降一半
        self.down = nn.AvgPool2d((2, 1))
        self.layer1 = nn.Sequential(ResBlock2D(width, width),
                                    ResBlock2D(width, width))
        self.layer2 = nn.Sequential(ResBlock2D(width, width * 2, 2),
                                    ResBlock2D(width * 2, width * 2))
        self.layer3 = nn.Sequential(ResBlock2D(width * 2, width * 4, 2),
                                    ResBlock2D(width * 4, width * 4))

        self.pool = nn.AdaptiveAvgPool2d(1)
        feat_dim = width * 4

        # ---- 频域分支（时间轴 FFT，捕获运动周期）----
        self.freq_conv = nn.Sequential(
            nn.Conv2d(1, 16, 3, 1, 1, bias=False),
            nn.BatchNorm2d(16), nn.GELU(),
            nn.Conv2d(16, 16, 3, 2, 1, bias=False),
            nn.BatchNorm2d(16), nn.GELU(),
            nn.AdaptiveAvgPool2d(1))
        feat_dim += 16

        self.dropout = nn.Dropout(0.3)

        # ---- 任务头 ----
        self.head_act = nn.Linear(feat_dim, n_class)
        self.head_coarse = nn.Linear(feat_dim, n_coarse)
        self.head_pres = nn.Linear(feat_dim, n_pres)
        if use_domain_head:
            self.domain_head = nn.Sequential(
                nn.Linear(feat_dim, 64), nn.GELU(),
                nn.Dropout(0.3), nn.Linear(64, n_domain))
        if use_recon:
            # 自监督：从特征重建子载波剖面
            self.recon_head = nn.Sequential(
                nn.Linear(feat_dim, 128), nn.GELU(),
                nn.Linear(128, n_sub))

    def forward(self, x, grl_alpha=1.0, room=None):
        """
        x: [B, 1, K, T]  （与 Transformer 版同输入格式）
        内部转成 [B, 1, T, K] 图像
        room: 房间适配器档位（配合外挂 self.lora 模块；None = 不适配）
        """
        if x.dim() == 4:
            xin = x[:, 0]                       # [B, K, T]
        else:
            xin = x
        img = xin.permute(0, 2, 1).unsqueeze(1)  # [B,1,T,K]
        target_prof = xin.mean(dim=2)            # [B,K]

        h = self.stem(img)
        h = self.down(h)
        h = self.layer1(h)
        h = self.layer2(h)
        h = self.layer3(h)
        f1 = self.pool(h).flatten(1)             # [B, width*4]

        # 频域：沿时间轴做 rfft，取幅度
        spec = torch.abs(torch.fft.rfft(xin, dim=2))   # [B, K, T//2+1]
        spec = spec.unsqueeze(1)                        # [B,1,K,F]
        f2 = self.freq_conv(spec).flatten(1)            # [B,16]

        feat = self.dropout(torch.cat([f1, f2], dim=1))
        # 房间适配器注入点：特征 → 任务头之间（外挂 self.lora，None 则旁路）
        lora = getattr(self, "lora", None)
        if lora is not None and room is not None:
            feat = lora(feat, room)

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


# ============================================================
# 自监督：掩码重建模型（MAE 风格，用于预训练）
# ============================================================
class CSIMAE(nn.Module):
    """
    掩码自编码器：遮住部分 CSI，让网络重建
    学到的是"CSI 长什么样"的通用结构，不用标签
    """
    def __init__(self, n_sub=64, window=200, width=16):
        super().__init__()
        self.encoder = CSICNN(n_sub=n_sub, window=window,
                              use_domain_head=False, use_recon=False,
                              width=width)
        feat_dim = width * 4 + 16
        # 解码器：从特征重建整块 CSI 图像
        self.decoder = nn.Sequential(
            nn.Linear(feat_dim, 256), nn.GELU(),
            nn.Linear(256, 16 * 25 * 8), nn.GELU())
        self.out = nn.Sequential(
            nn.Conv2d(16, 8, 3, 1, 1), nn.GELU(),
            nn.Upsample(size=(window, n_sub), mode="bilinear",
                        align_corners=False),
            nn.Conv2d(8, 1, 3, 1, 1))

    def forward(self, x):
        out = self.encoder(x)
        f = out["feat"]
        h = self.decoder(f).view(-1, 16, 25, 8)
        return self.out(h)          # [B,1,T,K]


if __name__ == "__main__":
    print("=" * 74)
    print("CSI-CNN 自测")
    print("=" * 74)

    net = CSICNN()
    print(f"\n参数量: {net.n_params():,}")

    x = torch.randn(4, 1, 64, 200)
    out = net(x, grl_alpha=0.5)
    print(f"\n输入 {tuple(x.shape)}")
    for k in ("act", "coarse", "pres", "domain", "recon", "feat"):
        if k in out:
            print(f"  {k:<8} -> {tuple(out[k].shape)}")

    print("\n任务头验证：")
    print(f"  动作 9 类 : {out['act'].shape[1] == 9}")
    print(f"  粗类 3 类 : {out['coarse'].shape[1] == 3}")
    print(f"  存在 2 类 : {out['pres'].shape[1] == 2}")
    print(f"  域 9 类   : {out['domain'].shape[1] == 9}")

    mae = CSIMAE()
    print(f"\n自监督 MAE 参数量: {mae.n_params() if hasattr(mae,'n_params') else sum(p.numel() for p in mae.parameters()):,}")
    rec = mae(x)
    print(f"  重建输出 {tuple(rec.shape)}（应等于输入形状 {tuple(x.shape)}）")

    import time
    net.eval()
    t0 = time.time()
    with torch.no_grad():
        for _ in range(5):
            net(torch.randn(32, 1, 64, 200))
    dt = (time.time() - t0) / 5
    print(f"\n性能：批大小 32 前向 {dt*1000:.0f} ms")
    print(f"  预计 15998 样本 1 轮（500 批）≈ {dt*500:.0f} 秒")
    print("=" * 74)
