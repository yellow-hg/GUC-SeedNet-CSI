# -*- coding: utf-8 -*-
"""统一缓存读取、按录制段切分、类平衡批采样、输入张量构造。"""

from __future__ import annotations

import os
import random
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import torch

from omni_csi.ontology import CLASSES, DATASETS, N_CLASS

ROOT = r"F:\newwork"
CACHE = os.path.join(ROOT, "omni_csi", "cache")
WIN = 200
N_SUB = 64


@dataclass
class Corpus:
    name: str
    X: np.ndarray
    y: np.ndarray
    seg: np.ndarray
    seg_names: np.ndarray
    domain: np.ndarray
    subject: np.ndarray
    k_real: int
    qc: np.ndarray

    @property
    def n_seg(self) -> int:
        return len(self.seg_names)

    def seg_label(self) -> dict[int, int]:
        out = {}
        for s, lab in zip(self.seg, self.y):
            out[int(s)] = int(lab)
        return out

    def seg_domain(self) -> dict[int, int]:
        out = {}
        for s, d in zip(self.seg, self.domain):
            out[int(s)] = int(d)
        return out

    def seg_subject(self) -> dict[int, int]:
        out = {}
        for s, d in zip(self.seg, self.subject):
            out[int(s)] = int(d)
        return out

    def seg_to_idx(self) -> dict[int, list[int]]:
        out = defaultdict(list)
        for i, s in enumerate(self.seg):
            out[int(s)].append(i)
        return dict(out)


def load_corpus(name: str) -> Corpus:
    z = np.load(os.path.join(CACHE, f"{name}.npz"), allow_pickle=True)
    return Corpus(
        name=name,
        X=z["X"],
        y=z["y"].astype(np.int64),
        seg=z["seg"].astype(np.int64),
        seg_names=z["seg_names"],
        domain=z["domain"].astype(np.int64),
        subject=z["subject"].astype(np.int64),
        k_real=int(z["k_real"]),
        qc=z["qc"].astype(np.int64) if "qc" in z.files else np.zeros(len(z["y"]), np.int64),
    )


def load_corpora(names: list[str]) -> dict[str, Corpus]:
    return {n: load_corpus(n) for n in names}


# ---------------------------------------------------------------- splits
def _stratified_segments(corpus: Corpus, ratios=(0.7, 0.15, 0.15), seed=0) -> tuple[list[int], list[int], list[int]]:
    """按段标签分层切分，段内所有窗口一起走。"""
    rng = random.Random(seed)
    by_label = defaultdict(list)
    for s, lab in corpus.seg_label().items():
        by_label[lab].append(s)
    train, val, test = [], [], []
    for lab, segs in by_label.items():
        segs = sorted(segs)
        rng.shuffle(segs)
        n = len(segs)
        n_test = max(1, int(round(n * ratios[2]))) if (ratios[2] > 0 and n >= 3) else 0
        n_val = max(1, int(round(n * ratios[1]))) if (ratios[1] > 0 and n >= 3) else 0
        # 小类（n<3）全部训练，避免 val/test 单样本噪声
        if n >= 3:
            test.extend(segs[:n_test])
            val.extend(segs[n_test:n_test + n_val])
            train.extend(segs[n_test + n_val:])
        else:
            train.extend(segs)
    return sorted(train), sorted(val), sorted(test)


def split_indomain(corpora: dict[str, Corpus], seed=0) -> dict[str, tuple[list[int], list[int], list[int]]]:
    return {n: _stratified_segments(c, seed=seed) for n, c in corpora.items()}


def split_lodo(corpora: dict[str, Corpus], target: str, seed=0) -> dict[str, tuple[list[int], list[int], list[int]]]:
    """留一数据集：目标集全部测试；源集按段 85/15 分 train/val。"""
    out = {}
    for n, c in corpora.items():
        if n == target:
            out[n] = ([], [], list(range(c.n_seg)))
        else:
            tr, va, te = _stratified_segments(c, ratios=(0.85, 0.15, 0.0), seed=seed)
            out[n] = (tr, va, te)
    return out


def split_espfi_env(corpora: dict[str, Corpus], env: int, seed=0) -> dict[str, tuple[list[int], list[int], list[int]]]:
    c = corpora["espfi"]
    target = env - 1 if env >= 1 else 0
    seg_dom = c.seg_domain()
    train = [s for s, d in seg_dom.items() if d != target]
    test = [s for s, d in seg_dom.items() if d == target]
    # 从训练域按段 85/15 切 val
    labels = c.seg_label()
    rng = random.Random(seed)
    by_label = defaultdict(list)
    for s in train:
        by_label[labels[s]].append(s)
    tr, va = [], []
    for _, segs in by_label.items():
        segs = sorted(segs)
        rng.shuffle(segs)
        k = max(1, int(round(len(segs) * 0.15)))
        va.extend(segs[:k])
        tr.extend(segs[k:])
    return {"espfi": (sorted(tr), sorted(va), sorted(test))}


def split_espfi_subject(corpora: dict[str, Corpus], subj: int, seed=0) -> dict[str, tuple[list[int], list[int], list[int]]]:
    c = corpora["espfi"]
    target = subj - 1 if subj >= 1 else 0
    seg_sub = c.seg_subject()
    train = [s for s, d in seg_sub.items() if d != target]
    test = [s for s, d in seg_sub.items() if d == target]
    labels = c.seg_label()
    rng = random.Random(seed)
    by_label = defaultdict(list)
    for s in train:
        by_label[labels[s]].append(s)
    tr, va = [], []
    for _, segs in by_label.items():
        segs = sorted(segs)
        rng.shuffle(segs)
        k = max(1, int(round(len(segs) * 0.15)))
        va.extend(segs[:k])
        tr.extend(segs[k:])
    return {"espfi": (sorted(tr), sorted(va), sorted(test))}


def split_3do_day(corpora: dict[str, Corpus], day: int, seed=0) -> dict[str, tuple[list[int], list[int], list[int]]]:
    c = corpora["3do"]
    seg_dom = c.seg_domain()
    train = [s for s, d in seg_dom.items() if d != day]
    test = [s for s, d in seg_dom.items() if d == day]
    labels = c.seg_label()
    rng = random.Random(seed)
    by_label = defaultdict(list)
    for s in train:
        by_label[labels[s]].append(s)
    tr, va = [], []
    for _, segs in by_label.items():
        segs = sorted(segs)
        rng.shuffle(segs)
        k = max(1, int(round(len(segs) * 0.2)))
        va.extend(segs[:k])
        tr.extend(segs[k:])
    return {"3do": (sorted(tr), sorted(va), sorted(test))}


# ---------------------------------------------------------------- sampling
class BalancedBatchSampler:
    """每批从各数据集等量取样，数据集内按类均衡、类内按段均衡。

    同一录制段的窗口不会被拆到不同批（训练时每段只取一个窗口）。
    """

    def __init__(self, corpora: dict[str, Corpus], train: dict[str, list[int]],
                 per_ds: int = 16, steps: int = 120, seed=0,
                 offset: dict[str, int] | None = None):
        self.corpora = corpora
        self.train = train
        self.per_ds = per_ds
        self.steps = steps
        self.rng = random.Random(seed)
        self.offset = offset or {n: 0 for n in corpora}
        self.seg_label = {n: c.seg_label() for n, c in corpora.items()}
        self.seg_idx = {n: c.seg_to_idx() for n, c in corpora.items()}
        self.segs_by_class = {}
        for n, segs in train.items():
            d = defaultdict(list)
            for s in segs:
                d[self.seg_label[n][s]].append(s)
            self.segs_by_class[n] = {k: sorted(v) for k, v in d.items()}

    def __len__(self):
        return self.steps

    def __iter__(self):
        names = [n for n in self.train if self.train[n]]
        for step in range(self.steps):
            batch = []
            for n in names:
                classes = sorted(self.segs_by_class[n].keys())
                if not classes:
                    continue
                for j in range(self.per_ds):
                    lab = classes[(step * self.per_ds + j) % len(classes)]
                    seg = self.rng.choice(self.segs_by_class[n][lab])
                    idx = self.offset[n] + self.rng.choice(self.seg_idx[n][seg])
                    batch.append(idx)
            self.rng.shuffle(batch)
            yield batch


# ---------------------------------------------------------------- tensors
def make_input(X: np.ndarray, k_real: np.ndarray | int, train: bool = False,
               rng: np.random.Generator | None = None, channels: int = 4) -> torch.Tensor:
    """X: [B,200,64] float; k_real: [B] or int. 返回 [B,channels,64,200]。"""
    x = torch.as_tensor(X, dtype=torch.float32)
    b = x.shape[0]
    p = x * x
    p = p / (p.sum(dim=-1, keepdim=True) + 1e-8)
    mu = p.mean(dim=1, keepdim=True)
    sd = p.std(dim=1, keepdim=True) + 1e-6
    z = ((p - mu) / sd).clamp(-6, 6)
    d = torch.zeros_like(p)
    d[:, 1:] = p[:, 1:] - p[:, :-1]
    d = d * 8.0
    if isinstance(k_real, int):
        kk = torch.full((b,), k_real, dtype=torch.long)
    else:
        kk = torch.as_tensor(k_real, dtype=torch.long)
    mask = (torch.arange(N_SUB)[None, :] < kk[:, None]).float()
    mask = mask[:, None, :].expand(-1, WIN, -1)
    chans = [p, z, d, mask][:max(1, min(4, channels))]
    inp = torch.stack(chans, dim=1).permute(0, 1, 3, 2).contiguous()

    if train:
        if rng is None:
            rng = np.random.default_rng()
        nch = inp.shape[1]
        # 子载波丢弃
        drop = torch.as_tensor(rng.random((b, 1, N_SUB, 1)) < 0.08, dtype=torch.float32)
        inp[:, :nch] = inp[:, :nch] * (1 - drop)
        # 时间遮挡
        tmask = torch.as_tensor(rng.random((b, 1, 1, WIN)) < 0.08, dtype=torch.float32)
        inp[:, :nch] = inp[:, :nch] * (1 - tmask)
        # 子载波平移（模拟天线/几何变化）
        if rng.random() < 0.5:
            shift = int(rng.integers(-4, 5))
            inp[:, :nch] = torch.roll(inp[:, :nch], shifts=shift, dims=2)
        # 小噪声
        inp[:, :nch] = inp[:, :nch] + torch.as_tensor(
            rng.normal(0, 0.01, size=(b, nch, N_SUB, WIN)), dtype=torch.float32)
    return inp


def dataset_kreal(corpora: dict[str, Corpus], dataset_ids: np.ndarray) -> np.ndarray:
    out = np.zeros(len(dataset_ids), np.int64)
    for n, c in corpora.items():
        out[dataset_ids == DATASETS[n]["id"]] = c.k_real
    return out
