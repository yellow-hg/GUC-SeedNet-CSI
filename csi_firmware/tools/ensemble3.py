#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""ensemble3.py —— 三模型一致验证（9 类契约）

模型：
  A = raw/onsite_head_super.npz   （9 类，自采+开源辅助，78.8%）
  B = raw/onsite_head_P03.npz     （4 类，P03 专用，94.7%）
  C = raw/unified_model.pth       （5 类，真微调骨干，P03 holdout 94.0%）

C 适配器 `_CBackboneModel`：按 ckpt 构造 SeedNet（strict=False 加载），
只输出它认识的 5 类（empty/walk/run/sit/fall）；其余 4 类**不表态**。

输出契约（看板/接口共用，字段名不得改）：
  final_activity : 9 类之一 或 "不确定"
  conf, abstain, agreement, votes[], probs9{9 键},
  fall_state, presence, ratio

用法：
  python ensemble3.py --all
  python ensemble3.py --pattern raw/capture --limit 66
  from ensemble3 import Ensemble3; Ensemble3().predict(amp_window)
"""
from __future__ import annotations

import glob
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent
RAW = TOOLS / "raw"
ROOT = TOOLS.parents[1]
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(ROOT / "watchman_seed"))

CN9 = ["无人", "行走", "跑步", "转身", "跳跃", "挥手", "蹲下", "跌倒", "坐着"]
FALL = "跌倒"
CLASS5 = ["无人", "行走", "跑步", "坐着", "跌倒"]


def _softmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float64)
    x = x - x.max()
    e = np.exp(x)
    return e / (e.sum() + 1e-12)


class _HeadModel:
    """线性头（npz）：embedding → 标准化 → softmax。"""

    def __init__(self, path):
        path = Path(path)
        z = np.load(path, allow_pickle=True)
        self.coef = z["coef"].astype(np.float32)
        self.intercept = z["intercept"].astype(np.float32)
        self.classes = [str(c) for c in z["classes"]]
        self.mu = z["scaler_mean"].astype(np.float32) if "scaler_mean" in z \
            else np.zeros(self.coef.shape[1], np.float32)
        self.sd = z["scaler_scale"].astype(np.float32) if "scaler_scale" in z \
            else np.ones(self.coef.shape[1], np.float32)
        self.acc = float(z["acc"]) if "acc" in z else None
        self.name = path.name
        # 该头"认识"的类（其余类应弃权，不参与投票）
        self.supported = set(self.classes)
        self.emb_ref = (np.asarray(z["emb_ref"], np.float32)
                        if "emb_ref" in z else None)
        self.ref_thr = (float(z["ref_sim_threshold"])
                        if "ref_sim_threshold" in z else 0.95)

    def probabilities(self, emb: np.ndarray) -> dict[str, float]:
        e = np.asarray(emb, np.float32)
        # 域门控：该头只在其训练位置/域内表态（如 B= P03）；域外弃权
        if self.emb_ref is not None and len(self.emb_ref):
            en = e / (np.linalg.norm(e) + 1e-9)
            sim = float((self.emb_ref @ en).max())
            if sim < self.ref_thr:
                return {}
        x = (e - self.mu) / (self.sd + 1e-9)
        p = _softmax(x @ self.coef.T + self.intercept)
        return {c: float(v) for c, v in zip(self.classes, p)}


class _CBackboneModel:
    """unified_model.pth 适配器：真微调骨干 + 5 类头，只输出 5 类。"""

    def __init__(self, path, device: str = None):
        path = Path(path)
        import torch
        from train_unified import UnifiedNet, WIN, N_SUB  # noqa: F401
        self.torch = torch
        self.ck = torch.load(path, map_location="cpu", weights_only=False)
        self.net = UnifiedNet(str(RAW / "seednet_final.pth"))
        missing, unexpected = self.net.load_state_dict(self.ck["state"],
                                                       strict=False)
        self.net.eval()
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net.to(self.dev)
        self.classes = list(self.ck.get("classes", CLASS5))
        self.acc = self.ck.get("p03_holdout_acc")
        self.name = path.name
        self.supported = set(self.classes)
        self.missing = list(missing)
        self.unexpected = list(unexpected)

    def probabilities(self, amp: np.ndarray) -> dict[str, float]:
        from unified_dataset import csibench_norm
        a = np.asarray(amp, np.float32)
        x = csibench_norm(a)
        t = self.torch.from_numpy(x).unsqueeze(0).unsqueeze(0) \
            .permute(0, 1, 3, 2).to(self.dev)
        with self.torch.no_grad():
            logits, _ = self.net(t)
            p = self.torch.softmax(logits, 1)[0].cpu().numpy()
        return {c: float(v) for c, v in zip(self.classes, p)}


class Ensemble3:
    VOTE_CONF_MIN = 0.55       # 单模型置信度低于此 → 视为该模型弃权
    SOLO_CONF_MIN = 0.60       # 只有 1 个模型可用时，输出所需最低置信度

    def __init__(self, base=None, verbose: bool = True, device: str = None):
        self.models = []          # [(tag, kind, obj, weight)]
        self.c_model = None
        self.device = device
        self._load(base, verbose)

    # ---------- 加载 ----------
    def _load(self, base, verbose):
        from seed_core import Watchman
        self.backbone = base or Watchman(use_ensemble=False)

        for tag, fn, w in (("A_super9", "onsite_head_super.npz", 1.0),
                           ("B_p03", "onsite_head_P03.npz", 0.8)):
            p = RAW / fn
            if p.exists():
                try:
                    m = _HeadModel(p)
                    self.models.append((tag, "head", m, w))
                    if verbose:
                        print(f"[ens3] 载入 {tag} acc={m.acc:.3f} 类={m.classes}")
                except Exception as e:
                    print(f"[ens3] {tag} 加载失败 {e}")

        p = RAW / "unified_model.pth"
        if p.exists():
            try:
                self.c_model = _CBackboneModel(p, device=self.device
                                               or getattr(self.backbone, "dev", None))
                self.models.append(("C_unified", "backbone5", self.c_model, 1.0))
                if verbose:
                    print(f"[ens3] 载入 C_unified acc={self.c_model.acc} "
                          f"类={self.c_model.classes} "
                          f"missing={len(self.c_model.missing)} "
                          f"unexpected={len(self.c_model.unexpected)}")
            except Exception as e:
                print(f"[ens3] C_unified 加载失败（退化为两票）: {e}")
                self.c_model = None

    # ---------- 统一到 9 类空间 ----------
    _ALIAS = {
        "empty": "无人", "无人": "无人",
        "walk": "行走", "行走": "行走",
        "run": "跑步", "跑步": "跑步",
        "turn": "转身", "转身": "转身",
        "jump": "跳跃", "跳跃": "跳跃",
        "wave": "挥手", "挥手": "挥手",
        "squat": "蹲下", "蹲下": "蹲下",
        "fall": "跌倒", "跌倒": "跌倒",
        "sit": "坐着", "坐着": "坐着", "stand": "坐着",
    }

    def _to9(self, probs: dict[str, float]) -> dict[str, float]:
        out: dict[str, float] = {}
        for k, v in probs.items():
            k2 = self._ALIAS.get(k)
            if k2:
                out[k2] = out.get(k2, 0.0) + float(v)
        s = sum(out.values())
        return ({k: v / s for k, v in out.items()} if s > 0 else {})

    # ---------- 三模型一致验证 ----------
    def predict(self, amp: np.ndarray, base_out: dict | None = None) -> dict:
        base = base_out if base_out is not None else self.backbone.predict(amp)
        emb = np.asarray(base.get("embedding", np.zeros(128)), np.float32)

        # 1) 收集各模型分布（域外/低置信 → 该模型弃权）
        per_model = []       # (tag, p9, top, top_conf, weight, supported)
        for tag, kind, obj, w in self.models:
            try:
                p_raw = obj.probabilities(emb if kind == "head" else amp)
            except Exception:
                continue
            p9 = self._to9(p_raw)
            if not p9:
                continue
            sup = getattr(obj, "supported", set(CN9))
            top = max(p9, key=p9.get)
            cf = float(p9[top])
            if top not in sup or cf < self.VOTE_CONF_MIN:
                continue
            per_model.append((tag, p9, top, cf, w, sup))

        # 2) probs9：只对"支持该类"的模型做加权平均；9 键齐全
        probs9 = {}
        for c in CN9:
            cs = [(p9[c], w) for _t, p9, _top, _cf, w, sup in per_model if c in sup]
            probs9[c] = (sum(v * w for v, w in cs) / sum(w for _, w in cs)
                         if cs else 0.0)
        ssum = sum(probs9.values())
        probs9 = ({c: v / ssum for c, v in probs9.items()} if ssum > 0
                  else {c: 1.0 / len(CN9) for c in CN9})

        # 3) 逐类"可用模型"归一化评分（不支持的模型不投票）
        score = {c: probs9[c] for c in CN9}
        if not score or max(score.values()) <= 0:
            out = dict(base)
            out.update({"ensemble": True, "final_activity": "不确定",
                        "activity": "不确定", "conf": 0.0, "abstain": True,
                        "agreement": 0.0, "votes": [], "probs9": probs9,
                        "fall_state": "NONE", "ensemble_note": "无可用模型"})
            return out
        top = max(score, key=score.get)
        # 该类可用模型 = 支持该类的模型（且未弃权）
        avail = [m for m in per_model if top in m[5]]
        n_agree = sum(1 for _t, _p9, mt, _cf, _w, _sup in avail if mt == top)
        agreement = n_agree / max(len(avail), 1)

        if len(avail) == 1:
            # 只有 1 个模型认识这类（turn/jump/wave/squat 只有 A 认识）
            if score[top] >= self.SOLO_CONF_MIN:
                final, conf, abstain = top, float(score[top]), False
            else:
                final, conf, abstain = "不确定", float(score[top]), True
        elif n_agree >= 2:
            final, conf, abstain = top, float(score[top]), False
        else:
            final, conf, abstain = "不确定", float(score[top]), True

        # 4) 跌倒高危：A/C 两个"认识跌倒"的模型都判跌倒且 conf≥0.5
        fall_support = [m for m in per_model if FALL in m[5]]
        fall_hits = [m for m in fall_support
                     if m[2] == FALL and m[3] >= 0.5]
        fall_alarm = len(fall_hits) >= 2
        if final == FALL and not fall_alarm:
            final_state = "WATCH"
        elif fall_alarm:
            final_state = "CONFIRMED"
        else:
            final_state = "NONE"

        note = ("三票" if self.c_model is not None else "两票（C 未加载）")
        out = dict(base)
        out.update({
            "ensemble": True,
            "route": "ensemble3",
            "final_activity": final,
            "activity": final,
            "conf": round(conf, 4),
            "abstain": bool(abstain),
            "base_ood": base.get("ood_reason"),
            "agreement": round(agreement, 3),
            "votes": [{"model": t, "class": mt, "conf": round(cf, 3)}
                      for t, _p9, mt, cf, _w, _sup in per_model],
            "probs9": {c: round(v, 4) for c, v in probs9.items()},
            "fall_alarm": bool(fall_alarm),
            "fall_state": final_state,
            "presence": bool(base.get("presence", False)),
            "ratio": float(base.get("ratio", 0.0) or 0.0),
            "model_probs": {t: {c: round(p9.get(c, 0.0), 5) for c in CN9}
                            for t, p9, _mt, _cf, _w, _sup in per_model},
            "ensemble_note": (f"{n_agree}/{len(avail)} 可用模型一致；{note}"
                              + ("；单模型可用（B/C 弃权）" if len(avail) == 1
                                 else "")),
        })
        return out


    def predict_sequence(self, amps, trans=None, fsm=None):
        """多窗序列判决：逐窗 ensemble → Viterbi 平滑 → 跌倒状态机。

        trans: 由 temporal_viterbi.estimate_transitions 从训练集统计的转移矩阵；
        fsm:   fall_fsm.FallFSM 实例（None 则不跑 FSM）。
        返回逐窗结果列表（附加 smoothed_activity / fsm_state）。
        """
        import numpy as np
        from temporal_viterbi import viterbi_decode
        outs = [self.predict(a) for a in amps]
        if trans is not None and outs:
            P = np.array([[o["probs9"].get(c, 0.0) for c in CN9] for o in outs])
            states = viterbi_decode(P, trans)
            for o, s in zip(outs, states):
                o["smoothed_activity"] = CN9[int(s)]
        if fsm is not None and outs:
            r = fsm.run(outs)
            for o, st in zip(outs, r["states"]):
                o["fsm_state"] = st
            outs[0]["fsm_summary"] = {k: r[k] for k in
                                      ("confirmed", "false_alarm", "escalated")}
        return outs


# ==========================================================================
# 评测：新数据 66 段（P03）与旧数据抽样（P1/P2）分开报
# ==========================================================================
def _label_cn_from_name(path: str) -> str:
    import re
    base = os.path.basename(path)
    m = (re.match(r"segment_\d+_([A-Za-z_]+)\.csv$", base)
         or re.match(r"p\d+_([A-Za-z_]+)_\d+\.csv$", base))
    lab = (m.group(1).lower() if m else "unknown")
    return Ensemble3._ALIAS.get(lab, lab)


def _windows(a: np.ndarray, stride=100):
    for i in range(0, max(1, len(a) - 200), stride):
        w = a[i:i + 200]
        if len(w) < 200:
            return
        yield w


def eval_segments(ens: Ensemble3, files, tag: str, labels_note: str = "",
                  window: str = "decim"):
    per_class = defaultdict(lambda: {"windows": 0, "hits": 0,
                                     "agreement": [], "abstain": 0})
    per_seg = []
    tot = hit = 0
    for f in files:
        from csi_io import load_csi_csv
        ts, _r, amp, _p = load_csi_csv(f)
        a = np.asarray(amp, np.float32)[::2] if window == "decim" \
            else np.asarray(amp, np.float32)          # 200Hz→100Hz 或原始 200Hz
        expect = _label_cn_from_name(f)
        preds, ags, abst = [], [], []
        for w in _windows(a):
            r = ens.predict(w)
            preds.append(r["final_activity"])
            ags.append(r["agreement"])
            abst.append(r["abstain"])
            per_class[expect]["windows"] += 1
            per_class[expect]["hits"] += int(r["final_activity"] == expect)
            per_class[expect]["agreement"].append(r["agreement"])
            per_class[expect]["abstain"] += int(r["abstain"])
        if not preds:
            print(f"  !! 跳过 {os.path.basename(f)}（无可用窗口）")
            continue
        h = float(np.mean([p == expect for p in preds]))
        tot += len(preds); hit += sum(1 for p in preds if p == expect)
        per_seg.append({"stem": os.path.basename(f), "expect": expect,
                        "n_windows": len(preds),
                        "hit": round(h, 4),
                        "majority": Counter(preds).most_common(1)[0][0],
                        "agreement": round(float(np.mean(ags)), 3),
                        "abstain": round(float(np.mean(abst)), 3)})
        print(f"  {expect:<5}{os.path.basename(f)[:34]:<36}窗{len(preds):>3} "
              f"命中{h:>6.0%} 一致{np.mean(ags):.2f} 拒{np.mean(abst):.2f} "
              f"主判{Counter(preds).most_common(1)[0][0]}")
    summary = {
        "part": tag, "note": labels_note,
        "n_segments": len(per_seg), "n_windows": tot,
        "overall_hit": round(hit / max(tot, 1), 4),
        "per_class": {
            c: {"windows": v["windows"],
                "hit": round(v["hits"] / max(v["windows"], 1), 4),
                "agreement": round(float(np.mean(v["agreement"])), 3)
                if v["agreement"] else None,
                "abstain": round(v["abstain"] / max(v["windows"], 1), 4)}
            for c, v in sorted(per_class.items())},
        "segments": per_seg,
    }
    return summary


def old_sample_files(per_class=10):
    import re
    groups = defaultdict(list)
    for pat in ("p1_*.csv", "p2_*.csv"):
        for f in sorted(glob.glob(str(RAW / pat))):
            b = os.path.basename(f)
            m = re.match(r"p\d+_([A-Za-z_]+)_\d+\.csv$", b)
            lab = m.group(1) if m else "unknown"
            groups[lab].append(f)
    picked = []
    for lab, fs in sorted(groups.items()):
        picked += fs[:per_class]
    return picked


def contract_check(r: dict) -> tuple[bool, list[str]]:
    issues = []
    for k in ("final_activity", "conf", "abstain", "agreement", "votes",
              "probs9", "fall_state", "presence", "ratio"):
        if k not in r:
            issues.append(f"缺字段 {k}")
    if not isinstance(r.get("probs9"), dict) or set(r["probs9"]) != set(CN9):
        issues.append("probs9 不是 9 键")
    if r.get("final_activity") not in CN9 + ["不确定"]:
        issues.append("final_activity 越界")
    if r.get("fall_state") not in ("NONE", "WATCH", "CONFIRMED"):
        issues.append("fall_state 越界")
    for v in r.get("votes", []):
        for k in ("model", "class", "conf"):
            if k not in v:
                issues.append(f"vote 缺 {k}")
    return (not issues), issues


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default=str(RAW / "capture"))
    ap.add_argument("--all", action="store_true", help="新数据 + 旧数据抽样都跑")
    ap.add_argument("--limit", type=int, default=66)
    ap.add_argument("--old-per-class", type=int, default=10)
    ap.add_argument("--window", choices=["decim", "raw"], default="decim",
                    help="窗口口径：decim=200Hz→100Hz（C 训练域）；raw=原始 200Hz（A 训练域）")
    ap.add_argument("--old-only", action="store_true")
    ap.add_argument("--out", default=str(RAW / "ensemble3_eval.json"))
    args = ap.parse_args()

    ens = Ensemble3()
    print(f"[ens3] 模型数 {len(ens.models)}  C={'已加载' if ens.c_model else '未加载'}")

    # 契约快速检查
    from csi_io import load_csi_csv
    sample = sorted(glob.glob(os.path.join(args.pattern, "**", "segment_*.csv"),
                              recursive=True))[0]
    _ts, _r, amp, _p = load_csi_csv(sample)
    r0 = ens.predict(np.asarray(amp, np.float32)[::2][:200])
    ok, issues = contract_check(r0)
    print(f"[ens3] 输出契约：{'PASS' if ok else 'FAIL'} {issues}")
    print(f"[ens3] 示例：{r0['final_activity']} conf={r0['conf']} "
          f"votes={[(v['model'], v['class'], v['conf']) for v in r0['votes']]}")

    out = {"models": [t for t, _, _, _ in ens.models],
           "c_loaded": ens.c_model is not None,
           "c_missing": len(ens.c_model.missing) if ens.c_model else None,
           "contract_pass": ok, "contract_issues": issues,
           "contract_example": {k: r0[k] for k in
                                ("final_activity", "conf", "abstain",
                                 "agreement", "votes", "probs9", "fall_state",
                                 "presence", "ratio")}}

    files = ([] if args.old_only else
             sorted(glob.glob(os.path.join(args.pattern, "**", "segment_*.csv"),
                              recursive=True))[: args.limit])
    if files:
        print(f"\n=== 第一部分：新数据 P03（{len(files)} 段）===")
        p03 = eval_segments(ens, files, "P03_new",
                            "P03 新采 66 段；真实类别仅 empty/sit/walk/stand/run",
                            window=args.window)
        out["p03_new"] = p03
        print(f"\n[P03] 窗级总体命中 {p03['overall_hit']:.1%}（{p03['n_windows']} 窗）")
        print(f"{'类别':<6}{'窗数':>5}{'命中率':>8}{'一致度':>8}{'拒识率':>8}")
        for c, v in p03["per_class"].items():
            print(f"{c:<6}{v['windows']:>5}{v['hit']:>8.1%}"
                  f"{(v['agreement'] or 0):>8.2f}{v['abstain']:>8.1%}")

    if args.all or args.old_only:
        old = old_sample_files(args.old_per_class)
        print(f"\n=== 第二部分：旧数据抽样（P1/P2，每类 {args.old_per_class} 段，"
              f"共 {len(old)} 段）===")
        old_sum = eval_segments(ens, old, "old_P1P2_sample",
                                "旧数据来自 P1/P2 旧采集；旧数据无 sit（坐着）类",
                                window=args.window)
        out["old_sample"] = old_sum
        print(f"\n[旧数据] 窗级总体命中 {old_sum['overall_hit']:.1%}"
              f"（{old_sum['n_windows']} 窗）")
        print(f"{'类别':<6}{'窗数':>5}{'命中率':>8}{'一致度':>8}{'拒识率':>8}")
        for c, v in old_sum["per_class"].items():
            print(f"{c:<6}{v['windows']:>5}{v['hit']:>8.1%}"
                  f"{(v['agreement'] or 0):>8.2f}{v['abstain']:>8.1%}")

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    print(f"\n结果写入 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
