# -*- coding: utf-8 -*-
r"""
守望 Seed 平台 · 核心库
  - WitnessChain : sqlite 哈希链（防篡改事件日志）
  - VectorStore  : CSI 嵌入向量持久化 + kNN 检索（漂移检测/校准的基础）
  - Watchman     : 模型推理封装（存在闸门 + 9 类动作 + 80 维嵌入）
"""
import os, sys, json, time, sqlite3, hashlib, threading

import numpy as np

_WATCH_ROOT = os.environ.get("WATCHMAN_ROOT") or os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
TOOLS = os.path.join(_WATCH_ROOT, "csi_firmware", "tools")
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)

import config  # noqa: E402  （tools/config.py：集中配置）

# 冠军模型选择链：现场校准模型（若存在）→ 全能王 SeedNet → RuSeedNet v2 → super2wh → cnn_v3 兜底
SEEDNET_ONSITE = os.path.join(TOOLS, "raw", "seednet_onsite.pth")   # deploy_calibrate.py 产出
_CANDIDATES = [
    SEEDNET_ONSITE,                                        # 现场一键校准模型（存在则优先）
    os.path.join(TOOLS, "raw", "seednet_final.pth"),      # SeedNet 权重（成绩口径见 SSOT；旧 78 点段已作废）
    os.path.join(TOOLS, "raw", "riseednet2_final.pth"),   # RuSeedNet v2
    os.path.join(TOOLS, "raw", "super2wh_final.pth"),     # super2wh（旧协议成绩已作废）
    os.path.join(TOOLS, "raw", "cnn_v3.pth"),             # cnn_v3 历史基准（旧协议成绩已作废）
]
MODEL_PATH = next((p for p in _CANDIDATES if os.path.exists(p)),
                  os.path.join(TOOLS, "raw", "cnn_v3.pth"))
DATA_DIR = (os.environ.get("WATCHMAN_DATA_DIR")
             or os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
os.makedirs(DATA_DIR, exist_ok=True)

UNIFIED_CN = config.UNIFIED_CN

# ---------------- 见证链 ----------------
def _canon(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"))

class WitnessChain:
    """sqlite 哈希链：hash = sha256(prev_hash | ts | kind | payload)"""
    def __init__(self, db=os.path.join(DATA_DIR, "chain.db")):
        self.db = db
        self.lock = threading.Lock()
        con = sqlite3.connect(self.db)
        con.execute("""CREATE TABLE IF NOT EXISTS events(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT NOT NULL, kind TEXT NOT NULL,
            payload TEXT NOT NULL, prev_hash TEXT NOT NULL, hash TEXT NOT NULL)""")
        con.commit(); con.close()

    def _last_hash(self) -> str:
        con = sqlite3.connect(self.db)
        row = con.execute("SELECT hash FROM events ORDER BY id DESC LIMIT 1").fetchone()
        con.close()
        return row[0] if row else "GENESIS"

    def add(self, kind: str, payload: dict) -> dict:
        with self.lock:
            ts = time.strftime("%Y-%m-%dT%H:%M:%S")
            prev = self._last_hash()
            h = hashlib.sha256((prev + "|" + ts + "|" + kind + "|"
                                + _canon(payload)).encode("utf-8")).hexdigest()
            con = sqlite3.connect(self.db)
            con.execute("INSERT INTO events(ts,kind,payload,prev_hash,hash) "
                        "VALUES(?,?,?,?,?)", (ts, kind, _canon(payload), prev, h))
            con.commit(); con.close()
        return {"ts": ts, "kind": kind, "hash": h[:16] + "…"}

    def verify(self) -> dict:
        con = sqlite3.connect(self.db)
        rows = con.execute("SELECT id,ts,kind,payload,prev_hash,hash "
                           "FROM events ORDER BY id").fetchall()
        con.close()
        prev, bad = "GENESIS", None
        for (i, ts, kind, payload, ph, h) in rows:
            expect = hashlib.sha256((ph + "|" + ts + "|" + kind + "|"
                                     + payload).encode("utf-8")).hexdigest()
            if ph != prev or h != expect:
                bad = i; break
            prev = h
        return {"ok": bad is None, "length": len(rows), "first_bad_id": bad,
                "head": prev[:16] + "…" if rows else None}

    def tail(self, n=20) -> list:
        con = sqlite3.connect(self.db)
        rows = con.execute("SELECT id,ts,kind,payload FROM events "
                           "ORDER BY id DESC LIMIT ?", (n,)).fetchall()
        con.close()
        return [{"id": i, "ts": ts, "kind": k, "payload": json.loads(p)}
                for (i, ts, k, p) in reversed(rows)]

# ---------------- 向量库 ----------------
class VectorStore:
    """CSI 嵌入库：npz 持久化 + 余弦 kNN（用于相似事件检索与漂移监控）"""
    def __init__(self, path=os.path.join(DATA_DIR, "vectors.npz")):
        self.path = path
        self.lock = threading.Lock()
        if os.path.exists(path):
            z = np.load(path, allow_pickle=True)
            self.vecs = z["vecs"].astype(np.float32)
            self.meta = json.loads(str(z["meta"]))
        else:
            self.vecs = np.zeros((0, 0), np.float32)
            self.meta = []

    def add(self, vec, label: str, ts: str | None = None) -> int:
        v = np.asarray(vec, np.float32).reshape(-1)
        with self.lock:
            if self.vecs.size == 0:
                self.vecs = v.reshape(1, -1)
            else:
                assert v.shape[0] == self.vecs.shape[1], "维度不一致"
                self.vecs = np.vstack([self.vecs, v])
            self.meta.append({"ts": ts or time.strftime("%Y-%m-%dT%H:%M:%S"),
                              "label": label, "id": len(self.meta)})
            np.savez(self.path, vecs=self.vecs,
                     meta=np.array(json.dumps(self.meta, ensure_ascii=False)))
            return self.meta[-1]["id"]

    def search(self, vec, k=5) -> list:
        if self.vecs.size == 0:
            return []
        v = np.asarray(vec, np.float32).reshape(-1)
        vn, mn = v / (np.linalg.norm(v) + 1e-9), self.vecs / (
            np.linalg.norm(self.vecs, axis=1, keepdims=True) + 1e-9)
        sims = vn @ mn.T
        top = np.argsort(-sims)[:k]
        return [{"id": self.meta[i]["id"], "ts": self.meta[i]["ts"],
                 "label": self.meta[i]["label"], "score": float(sims[i])}
                for i in top]

    def drift(self, vec, baseline_label="基线") -> dict:
        """漂移检测：当前向量与最近 baseline_label 向量的余弦距离"""
        hits = [m for m in self.meta if m["label"] == baseline_label]
        if not hits:
            return {"calibrated": False}
        idx = {m["id"]: i for i, m in enumerate(self.meta)}
        ref = [self.vecs[idx[h["id"]]] for h in hits[-5:]]
        v = np.asarray(vec, np.float32).reshape(-1)
        v /= (np.linalg.norm(v) + 1e-9)
        sims = [float(v @ (r / (np.linalg.norm(r) + 1e-9))) for r in ref]
        return {"calibrated": True, "cos_to_baseline": float(np.mean(sims)),
                "drift": float(1 - np.mean(sims))}

    def count(self) -> int:
        return len(self.meta)

# ---------------- 推理封装 ----------------
class Watchman:
    """自动识别 arch：cnn(CSICNN) / seednet / riseednet；
    SeedNet 系自带判断层（拒识 τ + 类质心漂移）+ 相干门"""
    def __init__(self, model_path=MODEL_PATH, use_ensemble=True):
        import torch
        from cnn_model import CSICNN
        self.torch = torch
        ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
        self.T = float(ckpt.get("temperature", 1.0))
        self.arch = ckpt.get("arch", "cnn")
        self.tau = ckpt.get("tau")                 # SeedNet 系：拒识阈值
        self.centroids = ckpt.get("centroids")     # SeedNet 系：类质心
        st = ckpt["state"]
        key = next((k for k in st
                    if k.endswith("domain_head.3.weight")), None)
        n_domain = int(st[key].shape[0]) if key is not None else 12
        base = dict(n_sub=int(ckpt.get("n_sub", 64)),
                    window=int(ckpt.get("win", 200)), n_class=9)
        if self.arch == "seednet":
            from seednet_model import SeedNet
            self.net = SeedNet(n_coarse=3, n_domain=n_domain, **base)
            self.net.load_state_dict(ckpt["state"], strict=False)
        elif self.arch == "riseednet":
            from riseednet_model import RuSeedNet
            self.net = RuSeedNet(n_coarse=3, n_domain=n_domain, **base)
            self.net.load_state_dict(ckpt["state"], strict=False)
        else:
            self.net = CSICNN(n_coarse=3, n_domain=n_domain, **base)
            self.net.load_state_dict(ckpt["state"], strict=False)
        # 设备选择：SEED_DEVICE=cpu 强制 CPU（演示/无 GPU 机器），否则自动
        _req = (os.environ.get("SEED_DEVICE") or "").lower()
        if _req == "cpu":
            self.dev = "cpu"
        elif _req == "cuda":
            self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.net.to(self.dev).eval()
        # 空房间幅度基线（幅度闸门）：唯一数据源是 raw/amp_baseline.json（实测 9.15）
        # 原版硬编码 9.25，与实测差 1%，恰好把 ratio 从 0.882 推到 0.873，翻转 presence 判定
        self.baseline_amp = config.AMP_BASELINE_DEFAULT
        self.baseline_src = "default"
        if getattr(self, 'onsite', None):
            self.baseline_amp = float(self.onsite['amp_baseline'])  # 归一化/raw 域统一，覆盖默认 9.15
            self.baseline_src = 'onsite_head'
        try:
            bp = config.AMP_BASELINE_JSON
            if os.path.exists(bp):
                with open(bp, encoding="utf-8") as f:
                    bj = json.load(f)
                for k in ("amp_mean", "A0", "baseline", "mean"):
                    if k in bj:
                        self.baseline_amp = float(bj[k])
                        self.baseline_src = "raw/amp_baseline.json"
                        break
        except Exception:
            pass

        # ---- 现场头（P03）：embedding 复用，不动骨干；存在即替换 9 类头 ----
        self.head = "default"
        self.head_acc = None
        self.onsite = None
        try:
            hp = os.path.join(TOOLS, "raw", "onsite_head_P03.npz")
            if os.path.exists(hp):
                z = np.load(hp, allow_pickle=True)
                self.onsite = {
                    "coef": z["coef"].astype(np.float32),
                    "intercept": z["intercept"].astype(np.float32),
                    "classes": [str(c) for c in z["classes"]],
                    "class_indices": z["class_indices"].astype(np.int64),
                    "centroids": z["centroids"].astype(np.float32),
                    "emb_mu": z["emb_mu"].astype(np.float32),
                    "emb_var": z["emb_var"].astype(np.float32),
                    "mahal_threshold": float(z["mahal_threshold"]),
                    "cosine_threshold": float(z["cosine_threshold"]),
                    "active_baseline": float(z["active_baseline"]),
                    "active_tol": float(z["active_tol"]),
                    "amp_baseline": float(z["amp_baseline"]),
                    "acc": float(z["acc"]),
                    "emb_ref": z["emb_ref"].astype(np.float32)
                    if "emb_ref" in z else None,
                    "ref_sim_threshold": float(z["ref_sim_threshold"])
                    if "ref_sim_threshold" in z else 0.95,
                }
                self.head = "onsite_P03"
                self.head_acc = self.onsite["acc"]
                # 现场头的 amp_baseline 已是原始幅度域（9.15），与 ratio 同域
                self.baseline_amp = float(self.onsite["amp_baseline"])
                self.baseline_src = "onsite_head"
        except Exception as e:
            print(f"[seed_core] onsite 头加载失败（忽略，走默认头）: {e}")

        # ---- 三模型集成（A_super9 + B_p03 + C_unified）----
        # 仅在 A/B 头与 C 模型都存在时启用；否则保持原有单模型逻辑
        self.ens = None
        self.ensemble_enabled = False
        if use_ensemble:
            try:
                need = [os.path.join(TOOLS, "raw", n) for n in
                        ("onsite_head_super.npz", "onsite_head_P03.npz",
                         "unified_model.pth")]
                if all(os.path.exists(x) for x in need):
                    from ensemble3 import Ensemble3
                    self.ens = Ensemble3(base=self, verbose=False)
                    self.ensemble_enabled = self.ens.c_model is not None
            except Exception as e:
                print(f"[seed_core] Ensemble3 初始化失败（回退单模型）: {e}")
                self.ens = None

    def _ood(self, x, mean_amp, ratio, emb):
        """三道 OOD 护栏：幅度偏移 / 嵌入距离 / 活跃子载波异常。

        返回 [] 或原因列表；任一非空 → 上层强制 abstain、不告警。
        """
        if self.onsite is None or np.asarray(emb).shape[0] != self.onsite["coef"].shape[1]:
            return []
        z = self.onsite
        out = []
        if abs(ratio - 1.0) > 0.6:
            out.append("amp_offset")
        e = np.asarray(emb, np.float32)
        e = e / (np.linalg.norm(e) + 1e-9)
        sim = float((z["centroids"] @ e).max()) if len(z["centroids"]) else 1.0
        sim_ref = 1.0
        if z.get("emb_ref") is not None:
            sim_ref = float((z["emb_ref"] @ e).max())
        if sim < z["cosine_threshold"] or sim_ref < z["ref_sim_threshold"]:
            out.append("embedding_far")
        d = float(np.sqrt(((np.asarray(emb, np.float32) - z["emb_mu"]) ** 2
                           / z["emb_var"]).sum()))
        if d > z["mahal_threshold"]:
            out.append("embedding_mahal")
        x = np.asarray(x, np.float32)
        act = int((x.std(axis=0) > max(1e-4, 0.02 * float(x.mean() + 1e-6))).sum())
        if abs(act - z["active_baseline"]) / max(z["active_baseline"], 1.0) > z["active_tol"]:
            out.append("active_subcarriers")
        return out

    def _prep(self, amp):
        x = np.asarray(amp, np.float32)
        assert x.ndim == 2, "需要 [T, K] 幅度窗"
        from unified_dataset import csibench_norm
        p = csibench_norm(x)
        t = self.torch.from_numpy(p).unsqueeze(0).unsqueeze(0).permute(0, 1, 3, 2)
        return x, t.to(self.dev)          # [1,1,K,T]

    def _predict_plain(self, amp) -> dict:
        from riseednet_model import coherence_score
        x, t = self._prep(amp)
        mean_amp = float(np.mean(amp))
        ratio = mean_amp / self.baseline_amp
        coh = coherence_score(x)
        with self.torch.no_grad():
            out = self.net(t)
            emb_src = out.get("embed", out["feat"])[0]
            emb = emb_src.cpu().numpy()
            use_onsite = (self.onsite is not None
                          and emb.shape[0] == self.onsite["coef"].shape[1])
            if not use_onsite:
                prob = self.torch.softmax(out["act"] / self.T, 1)[0].cpu().numpy()
            else:
                z = self.onsite
                lg = emb @ z["coef"].T + z["intercept"]
                lg = lg - lg.max()
                p_on = np.exp(lg)
                p_on = p_on / (p_on.sum() + 1e-12)
                prob = np.zeros(len(UNIFIED_CN), np.float32)
                prob[z["class_indices"]] = p_on
        idx = int(prob.argmax())
        conf = float(prob[idx])
        r = {
            "presence": bool(ratio < config.PRESENCE_RATIO or ratio > 1.12),
            "amp_mean": mean_amp, "ratio": round(ratio, 3),
            "activity": UNIFIED_CN[idx], "conf": round(conf, 4),
            "probs": {UNIFIED_CN[i]: round(float(p), 4)
                      for i, p in enumerate(prob) if p >= 0.02},
            "embedding": [round(float(v), 5) for v in emb],
            "fall_alarm": bool(idx == 7 and conf >= 0.5),
            "coherence": coh,
        }
        if self.onsite is not None and len(emb) == self.onsite["coef"].shape[1]:
            r["head"] = self.head
            r["head_acc"] = round(float(self.head_acc), 4)
        # ---- OOD 护栏（任一触发 → 拒识且不告警）----
        ood = self._ood(x, mean_amp, ratio, emb)
        if ood:
            r["ood_reason"] = ood
            r["abstain"] = True
            r["fall_alarm"] = False
            r["fall_alarm_confirmed"] = False
        # ---- AI 判断层 ----
        if self.centroids is not None:
            c = np.asarray(self.centroids, np.float32)
            e = np.asarray(r["embedding"], np.float32)
            e = e / (np.linalg.norm(e) + 1e-9)
            cn = c / (np.linalg.norm(c, axis=1, keepdims=True) + 1e-9)
            r["drift"] = round(float(1 - (cn @ e).max()), 4)
        if self.tau is not None:
            r["abstain"] = bool(conf < self.tau)
        # OOD 优先级最高：任何护栏触发都必须拒识且不告警（覆盖 tau 的判断）
        if r.get("ood_reason"):
            r["abstain"] = True
            r["fall_alarm"] = False
        if r["fall_alarm"] and not r.get("abstain", False):
            r["fall_alarm_confirmed"] = True
        return r


    def predict(self, amp) -> dict:
        """对外入口：三模型集成可用时走 Ensemble3（9 类契约），否则单模型。"""
        base = self._predict_plain(amp)
        if self.ens is not None:
            try:
                return self.ens.predict(amp, base_out=base)
            except Exception as e:
                base["ensemble_error"] = str(e)
                return base
        return base

# ---------------- 三层异构路由（部署最终形态） ----------------
class DualWatchman:
    """主判官 SeedNet 全能王（判断层齐全）+ 交叉复核 super2n 通用王
    + 跌倒双王确认路由；predict(amp) 接口与 Watchman 完全兼容（drop-in）。

    路由规则（实测依据 ensemble_dual.py）：
      · 动作     = 主判官输出；主判官拒识且交叉复核(置信≥0.6 且类别一致)时恢复
      · 一致性   = 双王 argmax 是否一致（不一致打"低一致"标签）
      · 跌倒路由 = 双王同判跌倒 → CONFIRMED（三级确认缺 hybrid 时为双级）
                   单王判跌倒 → WATCH（观察级，不触发告警）
      · 相干门   = 主判官尖刺比门（低分 → 事件关注语义，交动作头判别）
    """
    def __init__(self, primary_path=None, cross_path=None):
        # 主判官默认走候选链（现场校准模型存在时优先）
        p = primary_path or MODEL_PATH
        c = cross_path or os.path.join(TOOLS, "raw", "super2n_final.pth")
        if not os.path.exists(p):
            p = MODEL_PATH
        if not os.path.exists(c):
            c = p
        self.primary = Watchman(p, use_ensemble=True)
        self.cross = Watchman(c, use_ensemble=False)
        self.hybrid = None          # 成员 hybrid(AP 0.982) 三确认：P2 按其
                                    # predict_clip 特征管线接入后置 True

    def __getattr__(self, name):    # 未显式定义的属性代理到主判官（dev/T/arch）
        return getattr(self.primary, name)

    def predict(self, amp) -> dict:
        rp = self.primary.predict(amp)
        rc = self.cross.predict(amp)
        agree = rp["activity"] == rc["activity"]
        cross_reliable = rc["conf"] >= 0.6

        # 拒识路由：主判官拒识时，交叉复核高分且同类 → 恢复类别
        abstain = bool(rp.get("abstain", False))
        final_activity = rp["activity"]
        if abstain and agree and cross_reliable:
            final_activity = rc["activity"]
            abstain = False
        # 拒识 / 无人时不给类别标签：否则看板会把 24% 置信度的乱猜当成"跌倒"
        if abstain:
            final_activity = "不确定"
        elif not rp.get("presence", True):
            final_activity = "无人"

        # 跌倒路由（双王确认制）
        pf, cf = rp["fall_alarm"], rc["fall_alarm"]
        # 双王同判也要求有最低置信度，否则静坐时两个模型都低分押"跌倒"会刷出假 WATCH
        both_fall = ((rp["activity"] == "跌倒") and (rc["activity"] == "跌倒")
                     and max(rp["conf"], rc["conf"]) >= 0.5)
        if pf and cf:
            fall_state = "CONFIRMED"
        elif pf or cf or both_fall:
            fall_state = "WATCH"
        else:
            fall_state = "NONE"

        # 主判官 OOD → 整条链路强制拒识、不告警（交叉模型也不许"救"）
        if rp.get("ood_reason"):
            abstain = True
            final_activity = "不确定"
            fall_state = "NONE"

        # 主判官启用三模型集成时：保留集成契约字段（votes/probs9/agreement 为 0~1）
        if "votes" in rp:
            votes_ens = rp.get("votes")
            probs9_ens = rp.get("probs9")
            agreement_ens = float(rp.get("agreement") or 0.0)
            final_ens = rp.get("final_activity", final_activity)
            abstain_ens = bool(rp.get("abstain", abstain))

        r = dict(rp)
        r.update({
            "final_activity": final_activity,
            "abstain": abstain,
            "cross_activity": rc["activity"],
            "cross_conf": rc["conf"],
            "agreement": agree,
            "fall_state": fall_state,
            "fall_alarm_confirmed": fall_state == "CONFIRMED",
            "route": "dual",
        })
        if rp.get("ood_reason"):
            r["ood_reason"] = rp["ood_reason"]
            r["fall_alarm"] = False
        if "votes" in rp:
            r["votes"] = votes_ens
            r["probs9"] = probs9_ens
            r["agreement"] = agreement_ens
            r["final_activity"] = final_ens
            r["activity"] = final_ens
            r["abstain"] = abstain_ens
            r["fall_state"] = rp.get("fall_state", r.get("fall_state"))
        return r
