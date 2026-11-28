# -*- coding: utf-8 -*-
r"""
RuSeedNet —— 守望融合骨干（RuView 优点 × SeedNet 底座）

在 SeedNet 四层（信号处理/深度学习/自我学习/AI判断）之上，并入 RuView 四个
被验证的优点（见 守望项目-实施记录/20- 号报告）：

  [RuView Top-K 思想 → 可学习版]
    SubcarrierAttention：按子载波时序统计(mean/std/峰谷) 做 2 头自注意力，
    输出每个子载波的软门控（= Top-K 方差选择的连续可学习版）

  [RuView MicroLoRA → 每房间适配器]
    RoomLoRA：rank-2 LoRA 残差（每房间仅 80×2×2+320 ≈ 640 参数），
    部署时按房间档案选择，S2 阶段配合 EWC 训练

  [RuView EWC++ → 防灾难遗忘]
    EWCHelper：S1 结束时估计 Fisher 信息对角阵；S2 微调时对骨干参数施加
    λ·F·(θ-θ*)²/2 惩罚 —— 解决 cnn_head 全量微调后 P1 崩到 6.5% 的问题

  [RuView Tier2 相干门 + 生命体征 → 确定性 DSP 层]
    coherence_score(amp)：Hampel 离群率 + 幅度跳变 → 接受/拒绝该测量
    breathing_bpm / heart_rate_bpm：带通 0.1-0.5 / 0.8-2.0 Hz + 过零 BPM
    （幅度口径，实验性；RuView 用相位口径需要 I/Q 原始数据）

继承 SeedNet 全部能力：Hampel 前端 / CSICNN 骨干 / MAE+SupCon 自学习 /
温度-拒识-质心 AI 判断。
"""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from cnn_model import CSICNN
from seednet_model import Hampel, supcon_loss, RoomLoRA   # noqa: F401 (re-export)


# ---------------- [RuView] 子载波注意力 ----------------
class SubcarrierAttention(nn.Module):
    """每子载波 [均值/标准差/峰谷差] → 1 层自注意力 → sigmoid 软门控"""
    def __init__(self, d=32, heads=2, ff=64):
        super().__init__()
        self.inp = nn.Linear(3, d)
        self.enc = nn.TransformerEncoderLayer(
            d_model=d, nhead=heads, dim_feedforward=ff,
            batch_first=True, dropout=0.1)
        self.gate = nn.Linear(d, 1)

    def forward(self, x):                     # x: [B,1,K,T]
        B, _, K, T = x.shape
        f = torch.stack([
            x.mean(-1).squeeze(1),
            x.std(-1).squeeze(1).nan_to_num(0.0),
            (x.amax(-1) - x.amin(-1)).squeeze(1)], dim=-1)   # [B,K,3]
        h = self.enc(self.inp(f))             # [B,K,d]
        g = torch.sigmoid(self.gate(h)).squeeze(-1)          # [B,K]
        return x * g[:, None, :, None], g


# ---------------- [RuView] 每房间 MicroLoRA ----------------
# RoomLoRA 已下沉至 seednet_model.py（SeedNet 与 RuSeedNet 共用同一实现）


# ---------------- [RuView] EWC 防灾难遗忘 ----------------
class EWCHelper:
    """S1 结束 register()；S2 penalty() 加进损失。只锁骨干（net.*），不锁适配器"""
    def __init__(self, lam: float = 100.0):
        self.lam = lam
        self.fisher = None
        self.star = None

    @torch.no_grad()
    def _backbone(self, net):
        return [(n, p) for n, p in net.named_parameters()
                if p.requires_grad and n.startswith("net.")]

    def register(self, net, X, y, idx, dev, n_batch=30, bs=32):
        from run_super2 import DS
        fisher = {n: torch.zeros_like(p) for n, p in self._backbone(net)}
        star = {n: p.detach().clone() for n, p in self._backbone(net)}
        net.eval()
        ce = nn.CrossEntropyLoss()
        seen = 0
        g = torch.Generator().manual_seed(1234)
        order = torch.randperm(len(idx), generator=g)[: n_batch * bs].numpy()
        for s in range(0, len(order), bs):
            ii = idx[order[s:s + bs]]
            ds = DS(X[ii], y[ii], np.zeros(len(ii), np.int64))
            dl = DataLoader_(ds, bs)
            for x, a, _ in dl:
                x, a = x.to(dev), a.to(dev)
                net.zero_grad()
                ce(net(x)["act"], a).backward()
                for n, p in self._backbone(net):
                    if p.grad is not None:
                        fisher[n] += p.grad.detach() ** 2
                seen += x.size(0)
        for n in fisher:
            fisher[n] /= max(seen, 1)
        self.fisher, self.star = fisher, star

    def penalty(self, net):
        if self.fisher is None:
            return torch.zeros(())
        loss = 0.0
        for n, p in self._backbone(net):
            loss = loss + (self.fisher[n] * (p - self.star[n]) ** 2).sum()
        return self.lam / 2 * loss


def DataLoader_(ds, bs):
    from torch.utils.data import DataLoader
    return DataLoader(ds, batch_size=bs, shuffle=True, num_workers=0)


# ---------------- [RuView] 相干门 + 生命体征（确定性 DSP） ----------------
def coherence_score(amp: np.ndarray, k: int = 5, nsigma: float = 3.0) -> dict:
    """测量质量分（尺度不变版）：对每子载波先做鲁棒 z-score（中位数/MAD），
    再统计 |z|>nsigma 的离群率 + 二阶差分相对跳变。score∈[0,1]，<0.5 建议拒绝。
    输入可以是原始幅度或功率归一化窗，结果一致。"""
    x = np.asarray(amp, np.float32)
    if x.ndim != 2 or x.shape[0] <= k:
        return {"score": 0.0, "accept": False, "reason": "窗长不足"}
    from numpy.lib.stride_tricks import sliding_window_view
    # 每子载波鲁棒 z-score（沿时间轴）：消除量纲差异（原始/归一化通吃）
    med0 = np.median(x, axis=0, keepdims=True)
    mad0 = np.median(np.abs(x - med0), axis=0, keepdims=True) + 1e-9
    z = (x - med0) / (1.4826 * mad0)
    win = sliding_window_view(z, k, axis=0)            # [T-k+1, K, k]
    med = np.median(win, axis=-1)
    mad = np.median(np.abs(win - med[..., None]), axis=-1)
    pad = (k - 1) // 2
    med = np.pad(med, ((pad, pad), (0, 0)))
    mad = np.pad(mad, ((pad, pad), (0, 0)))
    outliers = (np.abs(z - med) > nsigma * (1.4826 * mad + 1e-6)).mean()
    # 尖刺比 spikiness = p999(|d²|) / p50(|d²|)：平稳高斯噪声 ≈ 3.3（正态尾比），
    # 含跌倒/脉冲尖刺时 ≫ 10。除以自身分位 → 对任何量纲/缩放不变
    d2 = np.abs(np.diff(z, n=2, axis=0))
    p50 = float(np.quantile(d2, 0.5) + 1e-9)
    jump = float(np.quantile(d2, 0.999) / p50)
    # 校准（真实 ESP-Fi/归一化窗实测：离群率 ~3.6-9.8%，尖刺比 ~4.9-5.1）：
    # 加权组合而非乘积（乘积会把正常窗压到 0.5 以下）。低分 = 突变/污染窗，
    # 语义是「事件关注」（可能跌倒冲击或干扰），交由动作头判别，不直接丢弃
    q_o = min(outliers / 0.25, 1.0)
    q_j = min(jump / 40.0, 1.0)
    score = float(0.5 * (1 - q_o) + 0.5 * (1 - q_j))
    return {"score": round(score, 4), "accept": bool(score >= 0.5),
            "outlier_ratio": round(float(outliers), 5),
            "jump_ratio": round(jump, 3)}


def _bandpass_bpm(sig: np.ndarray, fs: float, lo: float, hi: float) -> float:
    from scipy.signal import butter, filtfilt
    if len(sig) < fs:                       # 至少 1 秒
        return float("nan")
    b, a = butter(4, [lo / (fs / 2), hi / (fs / 2)], btype="band")
    f = filtfilt(b, a, sig - sig.mean())
    zc = np.where(np.diff(np.sign(f)) != 0)[0]
    if len(zc) < 2:
        return float("nan")
    dur = len(sig) / fs
    return float(60.0 * len(zc) / (2 * dur))


def breathing_bpm(amp: np.ndarray, fs: float = 50.0) -> float:
    """呼吸率估计（0.1-0.5 Hz 带通 + 过零）。幅度口径，实验性"""
    sig = np.asarray(amp, np.float32).mean(axis=1)      # [T]
    bpm = _bandpass_bpm(sig, fs, 0.1, 0.5)
    return bpm if bpm == bpm else float("nan")


def heart_rate_bpm(amp: np.ndarray, fs: float = 50.0) -> float:
    """心率估计（0.8-2.0 Hz 带通 + 过零）。幅度口径，实验性"""
    sig = np.asarray(amp, np.float32).mean(axis=1)
    bpm = _bandpass_bpm(sig, fs, 0.8, 2.0)
    return bpm if bpm == bpm else float("nan")


# ---------------- 骨干 ----------------
class RuSeedNet(nn.Module):
    def __init__(self, n_sub=64, window=200, n_class=9, n_coarse=3,
                 n_domain=13, width=16, emb_dim=128, rooms=4):
        super().__init__()
        self.hampel = Hampel(5, 3.0)          # ① 信号处理：Hampel
        self.sca = SubcarrierAttention(d=32, heads=2)
        self.net = CSICNN(n_sub=n_sub, window=window, n_class=n_class,
                          n_coarse=n_coarse, n_domain=n_domain, width=width)
        feat_dim = width * 4 + 16
        self.proj = nn.Sequential(nn.Linear(feat_dim, 256), nn.GELU(),
                                  nn.Linear(256, emb_dim))
        self.lora = RoomLoRA(d=feat_dim, r=2, rooms=rooms, alpha=2.0)
        self.emb_dim = emb_dim

    def forward(self, x, grl_alpha=1.0, room: int | None = None):
        x = self.hampel(x)                    # ① 信号处理：Hampel
        x, gate = self.sca(x)                 # ② 子载波注意力（Top-K 可学习版）
        out = self.net(x, grl_alpha)          # ③ 骨干 + 多任务头
        feat = out["feat"]
        if room is not None:
            feat = self.lora(feat, room)      # ④ 每房间适配器（部署语义）
        out["feat_r"] = feat
        out["embed"] = F.normalize(self.proj(feat), dim=1)   # ⑤ 自学习嵌入
        out["sub_gate"] = gate
        return out

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


def load_mae_into_riseednet(net, enc_sd):
    """MAE 编码器（裸 CSICNN）→ RuSeedNet.net 前缀映射迁移"""
    cur = net.state_dict()
    filt = {}
    for k, v in enc_sd.items():
        kk = "net." + k
        if kk in cur and tuple(v.shape) == tuple(cur[kk].shape):
            filt[kk] = v
    net.load_state_dict(filt, strict=False)
    return len(filt)
