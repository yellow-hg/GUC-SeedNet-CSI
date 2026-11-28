# -*- coding: utf-8 -*-
r"""
CNN 版 LOSO 跨人实验 —— 补齐顶刊协议缺口（此前只有 RF 特征管线 47.7~50.4%）

协议（与 _loso_log.txt RF 版严格对齐，可同表对比）：
  数据    ESP-Fi HAR 全量 2240 段（4 环境 × 8 受试者 × 7 动作）
  降采样  100 Hz → 50 Hz 块平均（RF 实验结论：50Hz +2.63 点 p=0.028 显著）
  窗口    475 帧 → 2 个不重叠 200 帧窗（不足丢弃）
  归一化  csibench 逐时刻功率归一化（与我方全线一致）
  子载波  52 → 64 补零（pad_subcarriers）
  模型    CSICNN（205k，我方冠军骨干；n_domain=4 环境头存在但不入损失）
  训练    单阶段 10 轮 bs32 lr2e-3 余弦；Focal(act)+coarse+pres+recon；
          均衡采样；无 MAE（纯监督对照，MAE 消融另行）
  评估    LOSO 8 折：acc / 宏F1 / 跌倒F1 / 跌倒误报率，均值±std
注：ESP-Fi HAR 的官方协议是**受试者不交叉的 train/test split**（无验证集、按训练精度选最优模型）；本文件中出现的 LOSO 8 折是**本项目自行构造**的划分，不是该数据集官方评估设置。
  基准    RF 管线 100Hz 47.72±5.90 / 50Hz 50.36±5.80（跌倒F1 0.398/0.440）
          成员统计汇聚 CNN 50.2±6.6（同数据受试者 8 held-out）
  种子    0（与 RF 版单种子口径一致）

用法：F:\newwork\.venv-gpu\Scripts\python.exe loso_cnn.py
输出：stdout + raw/loso_cnn_results.json
"""
import os, sys, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score

from run_super2 import DS, batch_augment, FocalLoss, set_seed
from unified_dataset import csibench_norm, pad_subcarriers
from cnn_model import CSICNN

CACHE = r"F:\newwork\refs\espfi_cache.npz"
SEED = 0
EPOCHS = 10
BS = 32
WIN = 200

ACT_ID = [1, 2, 3, 4, 5, 6, 7]
ACT_NAME = {1: "跑步", 2: "行走", 3: "跳跃", 4: "蹲下",
            5: "挥手", 6: "转身", 7: "跌倒"}
CN = [ACT_NAME[a] for a in ACT_ID]
I_FALL = ACT_ID.index(7)
COARSE7 = [1, 1, 1, 0, 0, 1, 2]          # 运动/运动/运动/静止/静止/运动/跌倒风险


def set_seed(s):
    np.random.seed(s)
    torch.manual_seed(s)


def build_windows(X, ds=2):
    """时间轴块平均降采样（100→50Hz）→ 非重叠 200 帧窗 → 功率归一化 → 补 64 子载波"""
    n_t = (X.shape[1] // ds) * ds
    xa = X[:, :n_t, :].reshape(X.shape[0], n_t // ds, ds, X.shape[2]).mean(axis=2)
    segs = []
    for i in range(len(xa)):
        a = xa[i]
        for s in range(0, len(a) - WIN + 1, WIN):
            segs.append(a[s:s + WIN])
    out = np.zeros((len(segs), WIN, 64), np.float32)
    for i, s in enumerate(segs):
        p = pad_subcarriers(s.astype(np.float32))
        out[i] = csibench_norm(p)
    return out


class WinDS(torch.utils.data.Dataset):
    """已归一化窗 → [1,K,T] 张量 + 标签"""
    def __init__(self, Xw, y):
        self.X, self.y = Xw, y
    def __len__(self):
        return len(self.y)
    def __getitem__(self, i):
        t = torch.from_numpy(self.X[i]).unsqueeze(0).permute(0, 2, 1)  # [1,K,T]
        return t, int(self.y[i])


def eval_fold(net, Xw, y, idx, dev, T=1.0, bs=64):
    net.eval()
    ds = WinDS(Xw[idx], y[idx])
    dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0)
    yt, pr = [], []
    with torch.no_grad():
        for x, a in dl:
            xs = [x, torch.flip(x, dims=[3])]
            ps = [torch.softmax(net(xi.to(dev))["act"] / T, 1).cpu().numpy()
                  for xi in xs]
            pr.append(np.mean(ps, axis=0)); yt.append(a.numpy())
    return np.concatenate(yt), np.concatenate(pr)


def metrics_of(yte, yp):
    acc = accuracy_score(yte, yp)
    f1m = f1_score(yte, yp, average="macro", zero_division=0)
    tp = int(((yte == I_FALL) & (yp == I_FALL)).sum())
    fn = int(((yte == I_FALL) & (yp != I_FALL)).sum())
    fp = int(((yte != I_FALL) & (yp == I_FALL)).sum())
    tn = len(yte) - tp - fn - fp
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    f1f = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return dict(acc=acc, f1=f1m, fall_f1=f1f, fall_rec=rec,
                fall_prec=prec, fall_fpr=fpr)


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备: {dev}")
    t0 = time.time()
    print("=" * 78)
    print("CNN 版 LOSO 跨人实验（CSICNN 205k · 50Hz 块平均 · ESP-Fi 全量）")
    print("=" * 78)

    z = np.load(CACHE, allow_pickle=True)
    X, meta = z["X"], z["meta"]
    env, subj, act = meta[:, 0], meta[:, 1], meta[:, 2]
    print(f"  段数 {len(X)}  形状 {X.shape[1:]}")

    y7 = np.array([ACT_ID.index(a) for a in act], dtype=np.int64)
    Xw = build_windows(X)
    n_win_per = len(Xw) // len(X)
    subj_w = np.repeat(subj, n_win_per)
    act_w = np.repeat(y7, n_win_per)
    env_w = np.repeat(env, n_win_per)
    print(f"  50Hz 块平均 → 每段 {n_win_per} 窗，共 {len(Xw)} 窗 "
          f"形状 {Xw.shape[1:]}")

    set_seed(SEED)
    torch.set_num_threads(8)
    folds = []
    for s in sorted(set(subj_w.tolist())):
        te = np.where(subj_w == s)[0]
        tr = np.where(subj_w != s)[0]
        net = CSICNN(n_sub=64, window=WIN, n_class=7, n_coarse=3,
                     n_domain=4).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=2e-2)
        steps = (len(tr) // BS) * EPOCHS
        warm = int(steps * 0.1)
        fl = FocalLoss(gamma=2.0, alpha=None)
        ce = nn.CrossEntropyLoss(label_smoothing=0.05)
        co_t = torch.from_numpy(np.array(COARSE7, dtype=np.int64))
        pres_t = nn.CrossEntropyLoss(label_smoothing=0.05)

        ds_tr = WinDS(Xw[tr], act_w[tr])
        cnt = np.bincount(act_w[tr], minlength=7).clip(1).astype(np.float64)
        w = (1.0 / cnt[act_w[tr]])
        w = w / w.sum() * len(tr)
        sampler = torch.utils.data.WeightedRandomSampler(
            torch.tensor(w, dtype=torch.double), num_samples=len(tr),
            replacement=True)
        dl = DataLoader(ds_tr, batch_size=BS, sampler=sampler,
                        num_workers=0, drop_last=True)

        net.train()
        step = 0
        tf = time.time()
        for ep in range(EPOCHS):
            tot, n = 0.0, 0
            for x, a in dl:
                step += 1
                if step < warm:
                    cur = 2e-3 * (step + 1) / warm
                else:
                    p = (step - warm) / max(1, steps - warm)
                    cur = 2e-3 * 0.5 * (1 + np.cos(np.pi * p))
                for gg in opt.param_groups:
                    gg["lr"] = cur
                x, a = x.to(dev), a.to(dev)
                x = batch_augment(x)
                co = co_t[a.cpu()].to(dev)
                out = net(x)
                loss = fl(out["act"], a) + 0.3 * ce(out["coarse"], co) \
                    + 0.3 * pres_t(out["pres"], (a != 0).long()) \
                    + 0.1 * F.mse_loss(out["recon"], out["recon_target"])
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                opt.step()
                tot += loss.item() * x.size(0); n += x.size(0)
            print(f"  [S{s}] ep{ep+1}/{EPOCHS} loss={tot/max(n,1):.4f} "
                  f"({time.time()-tf:.0f}s)")

        yt, pr = eval_fold(net, Xw, act_w, te, dev, T=1.0)
        yp = pr.argmax(1)
        m = metrics_of(yt, yp)
        m.update(fold=s, n_test=len(te), loss_last=tot / max(n, 1))
        folds.append(m)
        print(f"  ▶ 受试者 {s}（测试 {len(te)} 窗）: acc={m['acc']*100:.2f}%  "
              f"宏F1={m['f1']:.3f}  跌倒F1={m['fall_f1']:.3f}  "
              f"误报={m['fall_fpr']:.3f}")

    accs = [f["acc"] for f in folds]
    f1s = [f["f1"] for f in folds]
    ff1 = [f["fall_f1"] for f in folds]
    fpr = [f["fall_fpr"] for f in folds]
    print("\n" + "=" * 78)
    print("LOSO 8 折汇总（均值 ± std）")
    print("-" * 78)
    print(f"  CNN 50Hz : acc {np.mean(accs)*100:.2f}% ± {np.std(accs)*100:.2f}   "
          f"宏F1 {np.mean(f1s):.3f} ± {np.std(f1s):.3f}   "
          f"跌倒F1 {np.mean(ff1):.3f}±{np.std(ff1):.3f}   "
          f"误报 {np.mean(fpr):.3f}")
    print("  RF  50Hz : acc 50.36% ± 5.80   宏F1 0.497±0.058   "
          "跌倒F1 0.440±0.105   误报 0.099   ←（_loso_log.txt）")
    print("  RF 100Hz : acc 47.72% ± 5.90   跌倒F1 0.398±0.117   误报 0.113")
    print("  成员CNN   : acc 50.2% ± 6.6（统计汇聚口径，子任务划分略异）")
    print("=" * 78)

    os.makedirs("raw", exist_ok=True)
    with open("raw/loso_cnn_results.json", "w", encoding="utf-8") as f:
        json.dump({"protocol": "CSICNN 205k, 50Hz block-avg, LOSO 8-fold, "
                               "seed0, T=1",
                   "folds": folds,
                   "summary": {"acc_mean": float(np.mean(accs)),
                               "acc_std": float(np.std(accs)),
                               "f1_mean": float(np.mean(f1s)),
                               "fall_f1_mean": float(np.mean(ff1)),
                               "fall_fpr_mean": float(np.mean(fpr))}},
                  f, ensure_ascii=False, indent=2)
    print(f"✅ 结果已保存 raw/loso_cnn_results.json  总用时 "
          f"{(time.time()-t0)/60:.1f} 分钟")


if __name__ == "__main__":
    main()
