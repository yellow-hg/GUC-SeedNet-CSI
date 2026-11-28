#!/usr/bin/env python3
"""在公开集上复现"站点 vs 受试者"的校准不对称性。

数据（本地已有）：
  ESP-Fi HAR : X[2240,950,52], meta=[env(1-4), subj(1-8), act(1-7), trial(1-10)]
  3DO        : amp[3733,400,52], act(3类), day(d1/d2/d3)

流水线：52 子载波补零到 64，中心裁到 200 帧，冻结 SeedNet 取 128 维嵌入，线性头。
协议：域内留出 / 跨环境零样本 + K 段校准 / 跨受试者 LOSO + K 段校准 / 跨天（3DO）。
"""
from __future__ import annotations
import json, sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

sys.path.insert(0, r"F:\newwork\csi_firmware\tools")
from seednet_model import SeedNet  # noqa: E402

REF = Path(r"F:\newwork\refs")
RAW = Path(r"F:\newwork\csi_firmware\tools\raw")
WIN = 200
DEV = "cuda" if torch.cuda.is_available() else "cpu"
KS = [5, 10]
REPEATS = 5


def to_windows(X, win=WIN):
    """[N,T,52] → [N,1,64,win]：中心裁切 + 补零到 64 子载波。"""
    N, T, S = X.shape
    if T >= win:
        s = (T - win) // 2
        Z = X[:, s:s + win, :]
    else:
        pad = np.zeros((N, win - T, S), np.float32)
        Z = np.concatenate([X, pad], axis=1)
    out = np.zeros((N, 1, 64, win), np.float32)
    out[:, 0, :S, :] = np.transpose(Z, (0, 2, 1))       # [N,64,win]
    # 逐时刻功率归一化（与自采管线一致）
    p = out ** 2
    den = p.sum(2, keepdims=True) + 1e-12
    return p / den


@torch.no_grad()
def embed(X, net, bs=128):
    out = []
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(X[i:i + bs]).to(DEV)
        out.append(net(xb)["embed"].cpu().numpy())
    return np.concatenate(out)


def fit_eval(Etr, ytr, Ete, yte):
    mu, sd = Etr.mean(0), Etr.std(0) + 1e-8
    clf = LogisticRegression(max_iter=2000, C=1.0).fit((Etr - mu) / sd, ytr)
    return accuracy_score(yte, clf.predict((Ete - mu) / sd)), (clf, mu, sd)


def fewshot(Etr, ytr, Ete, yte, k, rng, repeats=REPEATS):
    """从目标域每类抽 k 个样本加入训练，其余作为测试。"""
    accs = []
    classes = np.unique(yte)
    for _ in range(repeats):
        add, rest = [], []
        for c in classes:
            idx = np.where(yte == c)[0]
            if len(idx) <= k + 1:
                rest.extend(idx.tolist()); continue
            pick = rng.choice(idx, k, replace=False)
            add.extend(pick.tolist())
            rest.extend([i for i in idx if i not in set(pick.tolist())])
        if not rest:
            continue
        Ea = np.concatenate([Etr, Ete[add]]); ya = np.concatenate([ytr, yte[add]])
        acc, _ = fit_eval(Ea, ya, Ete[rest], yte[rest])
        accs.append(acc)
    return (float(np.mean(accs)), float(np.std(accs))) if accs else (float("nan"), 0.0)


def run_espfi(net, rng):
    z = np.load(str(REF / "espfi_cache.npz"), allow_pickle=True)
    X, meta = z["X"], z["meta"]
    env, subj, act = meta[:, 0], meta[:, 1], meta[:, 2]
    print(f"ESP-Fi: {len(X)} 样本 | 环境 {sorted(set(env.tolist()))} | 受试者 {sorted(set(subj.tolist()))}")
    E = embed(to_windows(X), net)
    res = {"n": int(len(X)), "n_env": int(len(set(env.tolist()))),
           "n_subj": int(len(set(subj.tolist()))), "n_class": int(len(set(act.tolist())))}

    # 域内
    idx = rng.permutation(len(E))
    cut = int(len(idx) * 0.75)
    a, _ = fit_eval(E[idx[:cut]], act[idx[:cut]], E[idx[cut:]], act[idx[cut:]])
    res["in_domain"] = round(float(a), 4)
    print(f"  域内留出: {a*100:.2f}%")

    # 跨环境：留出环境 4
    tr, te = env != 4, env == 4
    a0, _ = fit_eval(E[tr], act[tr], E[te], act[te])
    res["env_zero_shot"] = round(float(a0), 4)
    res["env_calib"] = {}
    for k in KS:
        m, s = fewshot(E[tr], act[tr], E[te], act[te], k, rng)
        res["env_calib"][f"K{k}"] = [round(m, 4), round(s, 4)]
    print(f"  跨环境零样本: {a0*100:.2f}% | K5 {res['env_calib']['K5'][0]*100:.2f}% | K10 {res['env_calib']['K10'][0]*100:.2f}%")

    # 跨受试者 LOSO
    accs, k5s, k10s = [], [], []
    for s_ in sorted(set(subj.tolist())):
        tr, te = subj != s_, subj == s_
        a0, _ = fit_eval(E[tr], act[tr], E[te], act[te])
        accs.append(a0)
        m5, _ = fewshot(E[tr], act[tr], E[te], act[te], 5, rng, 3)
        m10, _ = fewshot(E[tr], act[tr], E[te], act[te], 10, rng, 3)
        k5s.append(m5); k10s.append(m10)
    res["subj_loso"] = round(float(np.mean(accs)), 4)
    res["subj_loso_std"] = round(float(np.std(accs)), 4)
    res["subj_calib"] = {"K5": round(float(np.nanmean(k5s)), 4), "K10": round(float(np.nanmean(k10s)), 4)}
    print(f"  跨受试者 LOSO: {np.mean(accs)*100:.2f}% | K5 {np.nanmean(k5s)*100:.2f}% | K10 {np.nanmean(k10s)*100:.2f}%")
    return res


def run_3do(net, rng):
    z = np.load(str(REF / "3do_cache.npz"), allow_pickle=True)
    amp, act, day = z["amp"], z["act"], z["day"]
    names = [str(x) for x in z["act_names"]]
    print(f"3DO: {len(amp)} 窗 | 天数 {sorted(set(day.tolist()))} | 类别 {names}")
    E = embed(to_windows(amp), net)
    res = {"n": int(len(amp)), "days": int(len(set(day.tolist()))),
           "classes": names, "n_class": int(len(set(act.tolist())))}

    idx = rng.permutation(len(E)); cut = int(len(idx) * 0.75)
    a, _ = fit_eval(E[idx[:cut]], act[idx[:cut]], E[idx[cut:]], act[idx[cut:]])
    res["in_domain"] = round(float(a), 4)
    print(f"  域内留出: {a*100:.2f}%")

    # 跨天：d1+d2 → d3
    tr, te = day != 2, day == 2
    a0, _ = fit_eval(E[tr], act[tr], E[te], act[te])
    res["day_zero_shot"] = round(float(a0), 4)
    res["day_calib"] = {}
    for k in KS:
        m, s = fewshot(E[tr], act[tr], E[te], act[te], k, rng)
        res["day_calib"][f"K{k}"] = [round(m, 4), round(s, 4)]
    print(f"  跨天（d1+d2→d3）零样本: {a0*100:.2f}% | K5 {res['day_calib']['K5'][0]*100:.2f}% | K10 {res['day_calib']['K10'][0]*100:.2f}%")
    return res


def main():
    torch.manual_seed(0)
    net = SeedNet(n_sub=64, window=WIN, n_class=9, n_domain=13).to(DEV)
    ck = torch.load(str(RAW / "seednet_final.pth"), map_location=DEV, weights_only=False)
    r = net.load_state_dict(ck["state"], strict=False)
    with torch.no_grad():
        net.lora.B.zero_()          # LoRA 关闭 → 恒等
    net.eval()
    print(f"  缺失键（LoRA，已置零）：{list(r.missing_keys)}")
    print(f"冻结骨干已载入（{sum(p.numel() for p in net.parameters()):,} 参数）\n")

    rng = np.random.RandomState(0)
    out = {"pipeline": "52->64 pad, center crop 200, frozen SeedNet, linear head",
           "espfi": run_espfi(net, rng), "3do": run_3do(net, rng)}
    (RAW / "public_dataset_replication.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已写 {RAW/'public_dataset_replication.json'}")


if __name__ == "__main__":
    main()
