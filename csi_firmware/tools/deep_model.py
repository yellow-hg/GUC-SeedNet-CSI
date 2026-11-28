# -*- coding: utf-8 -*-
r"""
守望-Net：融合各家优点的模型

融合来源：
  · WiFlexFormer (TU Wien)  —— 词干 Conv1d + 高斯位置编码 + Transformer + Class Token
  · CSI-Bench (NeurIPS 2025) —— 逐时刻子载波功率归一化 + 多任务分类头
  · 我们自己的              —— 相干门质量特征 + 位置/存在辅助任务

架构：
    原始 CSI 幅度 [B, 1, 64子载波, T帧]
        ↓ CSI-Bench 归一化
        ↓ Conv1d stem (64→32) ×2
        ↓ 高斯位置编码
        ↓ Class Token + 4层 Transformer
        ↓ 共享表征 [B, 32]
        ├─ 动作头 (8 类)   ← 主任务
        ├─ 位置头 (2 类)   ← 辅助任务（P1/P2）
        └─ 存在头 (2 类)   ← 辅助任务
"""
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset
import torch.nn.functional as F
from einops import rearrange, einsum

import glob
import os


# ============================================================
# 1. 预处理：CSI-Bench 逐时刻子载波功率归一化
# ============================================================
def csibench_norm(amp):
    """amp: [..., T, K] → 同一时刻按子载波总功率归一化"""
    p = amp.astype(np.float32) ** 2
    s = p.sum(axis=-1, keepdims=True) + 1e-9
    return p / s


# ============================================================
# 2. 高斯位置编码（来自 WiFlexFormer / THAT）
# ============================================================
class GaussianPosition(nn.Module):
    def __init__(self, d_model, total_size, K=10):
        super().__init__()
        self.embedding = nn.Parameter(torch.zeros([K, d_model]))
        nn.init.xavier_uniform_(self.embedding, gain=1)
        self.total_size = total_size
        positions = torch.arange(total_size).unsqueeze(1).repeat(1, K)
        self.register_buffer("positions", positions)
        interval = total_size / K
        mu = [i * interval for i in range(K)]
        self.mu = nn.Parameter(torch.tensor(mu).unsqueeze(0))
        self.sigma = nn.Parameter(torch.ones([1, K]) * 50.0)

    def forward(self, x):
        batch, seq, d = x.shape
        assert self.total_size == seq, \
            f"位置编码长度 {self.total_size} 与输入 {seq} 不匹配"
        M = self._pdf(self.positions, self.mu, self.sigma)
        pos = torch.matmul(M, self.embedding).unsqueeze(0).expand(batch, -1, -1)
        return x + pos

    @staticmethod
    def _pdf(pos, mu, sigma):
        a = pos - mu
        log_p = -(a * a) / (2 * sigma) - torch.log(sigma) / 2
        return F.softmax(log_p, dim=1)


# ============================================================
# 3. 守望-Net
# ============================================================
class ShouWangNet(nn.Module):
    """
    参数:
        n_sub    : 子载波数（我们 64）
        window   : 时间帧数
        n_act    : 动作类别数（8）
        n_loc    : 位置类别数（2：P1/P2）
        n_pres   : 存在类别数（2）
    """
    def __init__(self, n_sub=64, window=400, n_act=8, n_loc=2, n_pres=2,
                 feature_dim=32, num_heads=16, num_layers=4,
                 dim_feedforward=64, K=10):
        super().__init__()
        self.n_sub = n_sub
        self.window = window

        # ---- Stem：沿子载波维度卷积（WiFlexFormer 做法）----
        self.stem = nn.Sequential(
            nn.Conv1d(n_sub, feature_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(feature_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Conv1d(feature_dim, feature_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(feature_dim),
            nn.GELU(),
            nn.Dropout(0.1))

        self.class_token = nn.Parameter(torch.randn(1, 1, feature_dim))
        self.pos_enc = GaussianPosition(feature_dim, window, K=K)

        layer = nn.TransformerEncoderLayer(
            d_model=feature_dim, nhead=num_heads,
            dim_feedforward=dim_feedforward, dropout=0.3,
            batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers,
                                             enable_nested_tensor=False)

        # ---- 多任务头（CSI-Bench 做法）----
        self.head_act = nn.Linear(feature_dim, n_act)
        self.head_loc = nn.Linear(feature_dim, n_loc)
        self.head_pres = nn.Linear(feature_dim, n_pres)

    def forward(self, x):
        """x: [B, 1, K, T] 已归一化的幅度"""
        if x.dim() == 4:
            x = x[:, 0]                       # [B, K, T]
        x = self.stem(x)                      # [B, 32, T]
        x = rearrange(x, "b f t -> b t f")    # [B, T, 32]
        x = self.pos_enc(x)

        B = x.size(0)
        tok = self.class_token.expand(B, -1, -1)
        x = torch.cat([tok, x], dim=1)        # [B, 1+T, 32]
        x = self.encoder(x)
        feat = x[:, 0]                        # class token 输出

        return {
            "act": self.head_act(feat),
            "loc": self.head_loc(feat),
            "pres": self.head_pres(feat),
            "feat": feat,
        }


# ============================================================
# 4. 数据集
# ============================================================
CLASS_LIST = ["empty", "walk", "run", "turn", "jump", "wave", "squat", "fall"]
CLASS_CN = ["无人", "行走", "跑步", "转身", "跳跃", "挥手", "蹲下", "跌倒"]
LOC_LIST = ["p1", "p2"]


class CSIDataset(Dataset):
    """
    从我们的 CSV 读取，切成滑动窗口
    每个样本返回 (csi[1,K,T], act, loc, pres)

    参数:
        window    : 窗口帧数（降采样后）
        stride    : 滑动步长（降采样后）
        downsample: 时间降采样倍数（200Hz ÷ 4 = 50Hz 有效）
    """
    def __init__(self, samples, window=100, stride=100, normalize=True,
                 downsample=4):
        self.window = window
        self.stride = stride
        self.normalize = normalize
        self.downsample = downsample
        self.index = []          # (path, act, loc, pres, start_frame, pad)
        self.cache = {}

        from csi_io import load_csi_csv

        for s in samples:
            try:
                ts, rssi, amp, ph = load_csi_csv(s["path"])
            except Exception:
                continue
            # 时间降采样
            if downsample > 1:
                amp = amp[::downsample]
            if len(amp) < window:
                self.cache[s["path"]] = amp
                self.index.append((s["path"], s["act"], s["loc"],
                                   s["pres"], 0, True))
                continue
            self.cache[s["path"]] = amp
            for st in range(0, len(amp) - window + 1, stride):
                self.index.append((s["path"], s["act"], s["loc"],
                                   s["pres"], st, False))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        path, act, loc, pres, st, pad = self.index[i]
        amp = self.cache[path]
        if pad:
            x = np.zeros((self.window, amp.shape[1]), dtype=np.float32)
            x[:len(amp)] = amp
        else:
            x = amp[st:st + self.window]

        if self.normalize:
            x = csibench_norm(x)

        t = torch.from_numpy(x.astype(np.float32))
        t = t.unsqueeze(0).permute(0, 2, 1)         # [1, K, T]
        return t, act, loc, pres


def build_samples(sessions=("p1", "p2"), raw_dir="raw"):
    """扫描 raw 目录，构造样本列表（含位置标签）"""
    samples = []
    for si, sess in enumerate(sessions):
        for ci, tag in enumerate(CLASS_LIST):
            for f in sorted(glob.glob(os.path.join(raw_dir,
                                                   f"{sess}_{tag}_*.csv"))):
                samples.append({
                    "path": f,
                    "act": ci,
                    "loc": si,
                    "pres": 0 if tag == "empty" else 1,
                    "session": sess,
                    "tag": tag,
                })
    return samples


# ============================================================
# 5. 自测
# ============================================================
if __name__ == "__main__":
    print("=" * 70)
    print("守望-Net 自测")
    print("=" * 70)

    net = ShouWangNet(n_sub=64, window=400, n_act=8, n_loc=2, n_pres=2)
    n_param = sum(p.numel() for p in net.parameters())
    print(f"\n参数量: {n_param:,}  （WiFlexFormer 论文约 50,000）")

    x = torch.randn(4, 1, 64, 400)
    out = net(x)
    print(f"\n输入 {tuple(x.shape)}")
    for k in ("act", "loc", "pres", "feat"):
        print(f"  {k:<6} -> {tuple(out[k].shape)}")

    print("\n多任务头验证：")
    print(f"  动作 8 类 : {out['act'].shape[1] == 8}")
    print(f"  位置 2 类 : {out['loc'].shape[1] == 2}")
    print(f"  存在 2 类 : {out['pres'].shape[1] == 2}")

    # 数据加载测试
    print("\n" + "=" * 70)
    print("数据加载测试")
    print("=" * 70)
    smp = build_samples()
    print(f"扫描到 {len(smp)} 个 CSV")

    if smp:
        ds = CSIDataset(smp[:20], window=400, stride=400)
        print(f"窗口化后 {len(ds)} 个样本")
        x1, a1, l1, p1 = ds[0]
        print(f"单样本: CSI {tuple(x1.shape)}, act={a1}, loc={l1}, pres={p1}")
        print(f"归一化后总和 ≈ {float(x1.sum()):.4f}（应为 1.0）")
    print("=" * 70)
