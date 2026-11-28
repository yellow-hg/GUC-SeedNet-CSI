# -*- coding: utf-8 -*-
r"""
SeedNet —— 守望完整模型：信号处理 + 深度学习 + 自我学习 + AI 判断

四层一体：
  ① 信号处理（网络内置）：Hampel 滤波（中位数±3σ MAD 替换脉冲异常，GPU 实现）
     + 既有 FFT 频域分支 + csibench 功率归一化（DS 层）
  ② 深度学习骨干：CSICNN（2D 图像卷积 + 频域分支 + 多任务头 + GRL 域对抗）
  ③ 自我学习：MAE 掩码重建预训练 + 128 维监督对比嵌入（SupCon，
     无分类器也可用 1-NN 完成识别）+ 每类质心（漂移检测）
  ④ AI 判断：温度校准 + 置信拒识（覆盖门）+ 存在闸门 + 跌倒告警

用法：由 train_seednet.py 训练与评估；推理时 forward 返回的 dict 含
  act/coarse/pres/domain/recon/embed 全部输出。
"""
import torch
from torch import nn
import torch.nn.functional as F

from cnn_model import CSICNN


class Hampel(nn.Module):
    """Hampel 辨识器：滑动窗中位数 ±nsigma·MAD 替换脉冲异常值（GPU 实现）"""
    def __init__(self, k: int = 5, nsigma: float = 3.0):
        super().__init__()
        self.k, self.nsigma = k, nsigma

    def forward(self, x):                     # x: [B, C, K, T]
        k = self.k
        if x.size(-1) <= k:
            return x
        xu = x.unfold(-1, k, 1)               # [B,C,K,T-k+1,k]
        # 中位数 = 排序取中位元素（k 为奇数，ONNX 兼容写法，与 median 等价）
        s = xu.sort(-1).values
        med = s[..., k // 2]                  # [B,C,K,T-k+1]
        mad = (xu - med.unsqueeze(-1)).abs().sort(-1).values[..., k // 2]
        pad = (k - 1) // 2
        med = F.pad(med, (pad, pad))
        mad = F.pad(mad, (pad, pad))
        thr = self.nsigma * 1.4826 * mad + 1e-6
        return torch.where((x - med).abs() > thr, med, x)


def supcon_loss(z, labels, temperature: float = 0.1):
    """监督对比损失（SupCon）：同类样本拉近，异类推远"""
    z = F.normalize(z, dim=1)
    sim = z @ z.T / temperature
    b = z.size(0)
    eye = torch.eye(b, dtype=torch.bool, device=z.device)
    pos = (labels.unsqueeze(0) == labels.unsqueeze(1)) & ~eye
    if pos.sum() == 0:
        return torch.zeros((), device=z.device)
    log_prob = sim - torch.log(
        torch.exp(sim.masked_fill(eye, -1e9)).sum(1, keepdim=True) + 1e-9)
    n_pos = pos.sum(1)
    mean_pos = (log_prob * pos).sum(1) / n_pos.clamp(min=1)
    anchor = pos.any(1).float()
    return -(mean_pos * anchor).sum() / anchor.sum().clamp(min=1)


class RoomLoRA(nn.Module):
    """每房间 MicroLoRA 适配器（rank-r 残差）：B 零初始化 → 未训练时恒等映射。
    部署时按房间档案 room 选择；校准只训本模块（骨干全冻结 → 零遗忘）"""
    def __init__(self, d=80, r=2, rooms=4, alpha=2.0):
        super().__init__()
        self.d, self.r, self.rooms, self.alpha = d, r, rooms, alpha
        self.A = nn.Parameter(torch.zeros(rooms, d, r))
        self.B = nn.Parameter(torch.zeros(rooms, r, d))
        nn.init.normal_(self.A, 0, 0.02)

    def forward(self, feat, room: int = 0):   # feat: [B, d]
        return feat + self.alpha * (feat @ self.A[room] @ self.B[room])


class SeedNet(nn.Module):
    def __init__(self, n_sub=64, window=200, n_class=9, n_coarse=3,
                 n_domain=12, width=16, emb_dim=128, hampel_k=5,
                 hampel_sigma=3.0, rooms=4):
        super().__init__()
        self.hampel = Hampel(hampel_k, hampel_sigma)
        self.net = CSICNN(n_sub=n_sub, window=window, n_class=n_class,
                          n_coarse=n_coarse, n_domain=n_domain, width=width)
        feat_dim = width * 4 + 16
        self.proj = nn.Sequential(
            nn.Linear(feat_dim, 256), nn.GELU(),
            nn.Linear(256, emb_dim))
        self.lora = RoomLoRA(d=feat_dim, r=2, rooms=rooms)
        self.net.lora = self.lora            # 注入骨干：特征→头之间生效
        self.emb_dim = emb_dim

    def forward(self, x, grl_alpha=1.0, room: int | None = None):
        x = self.hampel(x)                    # ① 信号处理
        out = self.net(x, grl_alpha, room=room)  # ② 骨干（含房间适配器）
        out["embed"] = F.normalize(self.proj(out["feat"]), dim=1)  # ③ 自学习嵌入
        return out

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


def load_mae_into_seednet(net, enc_sd):
    """MAE 编码器（裸 CSICNN）→ SeedNet.net 前缀映射迁移"""
    cur = net.state_dict()
    filt = {}
    for k, v in enc_sd.items():
        kk = "net." + k
        if kk in cur and tuple(v.shape) == tuple(cur[kk].shape):
            filt[kk] = v
    net.load_state_dict(filt, strict=False)
    return len(filt)
