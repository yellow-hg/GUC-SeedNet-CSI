# -*- coding: utf-8 -*-
r"""
infer_backend.py —— 守望统一推理后端（树莓派 5 / PC 通用）

三种模式（`--backend`）：
  * torch ：完整三模型集成 Ensemble3（A_super9 + B_P03 + C_unified），
            输出 votes / probs9 / agreement / fall_state，功能与 PC 一致；
            需要装 torch（Pi 5 16GB 完全装得下；默认 CPU）。
  * onnx  ：ONNX 骨干 + numpy 现场头（A_super9 或房间头），
            快、省内存、**无需 torch**；输出 probs9（单模型，无 votes）。
  * auto  ：有 torch 且模型齐全 → torch（三模型）；否则自动回落 onnx。
            安装服务默认 auto：**无 torch 也能启动**，装了 torch 自动升级。

对外接口与 `seed_core.Watchman.predict(amp)` 一致；额外提供：
  * `.backend`             "torch" / "onnx"
  * `.ensemble`            bool
  * `.capabilities`        dict
  * `.embed(amp)`          [128] 嵌入（现场校准训练头用）
  * `.info()`              给 /health / backend_info.json 用

命令行（Pi 上排错/验收）：
  python infer_backend.py --check                 # 打印后端与能力
  python infer_backend.py --self-test             # 合成窗跑一次
  python infer_backend.py --csv raw/p2_walk_001.csv
  python infer_backend.py --backend torch --check
"""
import os
import sys
import json
import time
import argparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("WATCHMAN_ROOT") or os.path.dirname(os.path.dirname(HERE))
for _p in (HERE, os.path.join(ROOT, "watchman_seed"),
           os.path.join(ROOT, "csi_firmware", "tools"), ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

CN9 = ["无人", "行走", "跑步", "转身", "跳跃", "挥手", "蹲下", "跌倒", "坐着"]
FALL = "跌倒"
DEFAULT_THREADS = 4


def _threads():
    for k in ("WATCHMAN_ORT_THREADS", "OMP_NUM_THREADS"):
        try:
            v = int(os.environ.get(k, "0"))
            if v > 0:
                return v
        except ValueError:
            pass
    return DEFAULT_THREADS


def _raw_dir():
    cands = [os.environ.get("WATCHMAN_RAW"),
             os.path.join(HERE, "raw"),
             os.path.join(ROOT, "csi_firmware", "tools", "raw")]
    for c in cands:
        if c and os.path.isdir(c):
            return c
    return os.path.join(HERE, "raw")


def _torch_available():
    try:
        import importlib.util
        return importlib.util.find_spec("torch") is not None
    except Exception:
        return False


def _versions():
    out = {}
    try:
        import onnxruntime
        out["onnxruntime"] = onnxruntime.__version__
    except Exception:
        out["onnxruntime"] = None
    try:
        import torch
        out["torch"] = torch.__version__
    except Exception:
        out["torch"] = None
    out["omp_threads"] = os.environ.get("OMP_NUM_THREADS")
    return out


# ---------------------------------------------------------------------------
# torch 后端：完整 Ensemble3
# ---------------------------------------------------------------------------
class TorchBackend:
    def __init__(self, room_head=None, threads=None, verbose=True):
        threads = int(threads or _threads())
        os.environ["OMP_NUM_THREADS"] = str(threads)
        import torch
        torch.set_num_threads(threads)
        self.threads = threads
        from seed_core import Watchman
        self.wm = Watchman(use_ensemble=True)
        self.backend = "torch"
        self.ensemble = bool(getattr(self.wm, "ensemble_enabled", False))
        self.arch = getattr(self.wm, "arch", "seednet")
        self.dev = getattr(self.wm, "dev", "cpu")
        self.room_head = None
        self.capabilities = {"backend": "torch", "ensemble": self.ensemble,
                             "votes": self.ensemble, "probs9": True,
                             "on_pi_calibration": True, "gpu": False,
                             "torch": True, "onnx": False}
        if room_head and os.path.exists(room_head):
            try:
                from pathlib import Path
                from ensemble3 import _HeadModel
                hm = _HeadModel(Path(room_head))
                if self.wm.ens is not None:
                    self.wm.ens.models.insert(0, ("A_room", "head", hm, 1.0))
                    self.ensemble = True
                    self.capabilities["ensemble"] = True
                    self.capabilities["votes"] = True
                self.room_head = room_head
                self.capabilities["room_head"] = os.path.basename(room_head)
                if verbose:
                    print(f"[backend] torch 后端已挂载房间头: {os.path.basename(room_head)} "
                          f"(classes={len(hm.classes)})")
            except Exception as e:
                if verbose:
                    print(f"[backend] 房间头加载失败（忽略）: {e}")
        if verbose:
            models = [m[0] for m in getattr(getattr(self.wm, "ens", None), "models", [])]
            print(f"[backend] torch 后端就绪：ensemble={self.ensemble} models={models} "
                  f"threads={threads} dev={self.dev}")

    def predict(self, amp):
        r = self.wm.predict(amp)
        if "final_activity" not in r:
            r["final_activity"] = r.get("activity", "不确定")
        if "fall_state" not in r:
            r["fall_state"] = ("CONFIRMED" if r.get("fall_alarm_confirmed")
                               else ("WATCH" if r.get("fall_alarm") else "NONE"))
        if "probs9" not in r:
            probs = r.get("probs") or {}
            p9 = {c: float(probs.get(c, 0.0)) for c in CN9}
            s = sum(p9.values()) or 1.0
            r["probs9"] = {c: round(v / s, 4) for c, v in p9.items()}
        r.setdefault("route", "ensemble3" if self.ensemble else "torch_single")
        r["backend"] = "torch"
        r["ensemble"] = bool(self.ensemble)
        r.setdefault("votes", [])
        return r

    def embed(self, amp):
        """[128] embedding（用于现场校准训练线性头）。"""
        import torch
        x, t = self.wm._prep(amp)
        with torch.no_grad():
            out = self.wm.net(t)
            emb = out.get("embed", out["feat"])[0]
        return np.asarray(emb.cpu().numpy(), np.float32)

    def info(self):
        return {"backend": "torch", "ensemble": bool(self.ensemble),
                "capabilities": dict(self.capabilities),
                "threads": self.threads, "arch": self.arch, "device": self.dev,
                "models": [m[0] for m in getattr(getattr(self.wm, "ens", None), "models", [])],
                "room_head": os.path.basename(self.room_head) if self.room_head else None,
                "versions": _versions(), "updated": time.strftime("%Y-%m-%dT%H:%M:%S")}


# ---------------------------------------------------------------------------
# onnx 后端：单模型（+ 现场头），无 torch
# ---------------------------------------------------------------------------
class OnnxBackend:
    def __init__(self, onnx_path=None, head_path=None, baseline_json=None,
                 threads=None, room_head=None, verbose=True):
        threads = int(threads or _threads())
        os.environ["OMP_NUM_THREADS"] = str(threads)
        from onnx_infer import OnnxWatchman
        head = room_head if (room_head and os.path.exists(room_head)) else head_path
        self.ob = OnnxWatchman(onnx_path=onnx_path or None, head_path=head or None,
                               baseline_json=baseline_json or None,
                               intra_op_num_threads=threads, verbose=verbose)
        self.backend = "onnx"
        self.ensemble = False
        self.threads = threads
        self.arch = "onnx"
        self.dev = "cpu"
        self.capabilities = {"backend": "onnx", "ensemble": False,
                             "votes": False, "probs9": True,
                             "on_pi_calibration": True, "gpu": False,
                             "torch": False, "onnx": True}
        if head:
            self.capabilities["head"] = os.path.basename(head)

    def predict(self, amp):
        r = self.ob.predict(amp)
        r["backend"] = "onnx"
        r["ensemble"] = False
        r.setdefault("route", "onnx_single")
        return r

    def embed(self, amp):
        return np.asarray(self.ob.raw_outputs(amp)[1], np.float32)

    def info(self):
        return {"backend": "onnx", "ensemble": False,
                "capabilities": dict(self.capabilities),
                "threads": self.threads,
                "model": os.path.basename(self.ob.onnx_path),
                "head": os.path.basename(self.ob.head_path) if self.ob.head_path else None,
                "versions": _versions(), "updated": time.strftime("%Y-%m-%dT%H:%M:%S")}


# ---------------------------------------------------------------------------
def create_backend(kind="auto", room="", room_head=None, onnx_path=None,
                   head_path=None, baseline_json=None, threads=None,
                   verbose=True):
    """创建后端；返回对象带 .backend/.ensemble/.capabilities/.predict/.embed/.info。"""
    kind = (kind or os.environ.get("WATCHMAN_BACKEND") or "auto").lower()
    threads = int(threads or _threads())
    raw = _raw_dir()
    if kind in ("auto", "torch"):
        if _torch_available():
            try:
                be = TorchBackend(room_head=room_head, threads=threads, verbose=verbose)
                be.reason = "auto→torch（检测到 torch）" if kind == "auto" else "显式 torch"
                return be
            except Exception as e:
                if kind == "torch":
                    raise
                print(f"[backend] torch 后端不可用，回落 onnx：{e}")
        elif kind == "torch":
            raise RuntimeError("要求 --backend torch，但当前环境没有 torch；请 pip install torch")
    if verbose:
        print(f"[backend] 使用 onnx 后端（threads={threads}）")
    be = OnnxBackend(onnx_path=onnx_path, head_path=head_path,
                     baseline_json=baseline_json, threads=threads,
                     room_head=room_head, verbose=verbose)
    be.reason = "auto→onnx（无 torch）" if kind == "auto" else "显式 onnx"
    return be


def write_backend_info(backend, room="", path=None):
    """把后端信息写到 data/backend_info.json，供 /health 与看门狗读取。"""
    data_dir = os.environ.get("WATCHMAN_DATA_DIR") or os.path.join(
        ROOT, "watchman_seed", "data")
    path = path or os.path.join(data_dir, "backend_info.json")
    info = backend.info()
    info.update({"room": room or "", "reason": getattr(backend, "reason", "")})
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(info, f, ensure_ascii=False)
        os.replace(tmp, path)
    except Exception as e:
        print(f"[backend] 写 backend_info 失败（忽略）: {e}")
    return info


def read_backend_info(path=None):
    data_dir = os.environ.get("WATCHMAN_DATA_DIR") or os.path.join(
        ROOT, "watchman_seed", "data")
    path = path or os.path.join(data_dir, "backend_info.json")
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


# ---------------------------------------------------------------------------
def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="守望统一推理后端（torch 三模型 / onnx 轻量）")
    ap.add_argument("--backend", choices=["auto", "torch", "onnx"], default="auto")
    ap.add_argument("--room", default="")
    ap.add_argument("--room-head", default=None)
    ap.add_argument("--onnx", default=None)
    ap.add_argument("--head", default=None)
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--csv", default=None)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    be = create_backend(args.backend, room=args.room, room_head=args.room_head,
                        onnx_path=args.onnx, head_path=args.head,
                        baseline_json=args.baseline, threads=args.threads,
                        verbose=not args.json)
    info = write_backend_info(be, room=args.room)
    if args.check:
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return 0

    amp = None
    if args.csv:
        from onnx_infer import amp_from_csv
        amp = amp_from_csv(args.csv)
    else:
        rng = np.random.default_rng(0)
        amp = (6.5 + rng.normal(0, 0.15, (200, 64))).astype(np.float32)
    r = be.predict(amp)
    brief = {"backend": r.get("backend"), "ensemble": r.get("ensemble"),
             "final_activity": r.get("final_activity"), "conf": r.get("conf"),
             "abstain": r.get("abstain"), "route": r.get("route"),
             "fall_state": r.get("fall_state"),
             "votes": r.get("votes"), "probs9_keys": len(r.get("probs9") or {}),
             "probs9_top3": sorted((r.get("probs9") or {}).items(),
                                   key=lambda kv: -kv[1])[:3],
             "capabilities": be.capabilities,
             "torch_loaded": "torch" in sys.modules,
             "threads": be.threads}
    print(json.dumps(brief, ensure_ascii=False, indent=2 if not args.json else None))
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
