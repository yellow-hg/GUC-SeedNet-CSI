# -*- coding: utf-8 -*-
r"""
bench.py —— 守望 Pi 5 性能基准（可在 PC / Pi 上跑）

测量：
  * 单窗延迟（median / p95，ms）—— 输入 [200,64] 原始幅度窗
  * 吞吐（窗/秒，串行）
  * 常驻内存峰值 RSS（MiB）
  * 三模型集成 vs 单模型开销（torch 后端）
  * ONNX 单模型 vs torch 集成对比

用法：
  python bench.py                       # 有 torch 自动测 onnx+torch
  python bench.py --backend onnx --windows 50 --threads 4
  python bench.py --backend both --json
  python bench.py --backend both --md-out bench_pi5.md

注意：Pi 5 上的数字受散热/降频影响；先确认 `vcgencmd get_throttled` 为 0x0，
      governor=performance（install_pi5.sh 已设置）。
"""
import os
import sys
import json
import time
import platform
import argparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("WATCHMAN_ROOT") or os.path.dirname(os.path.dirname(HERE))
for _p in (HERE, os.path.join(ROOT, "csi_firmware", "tools"),
           os.path.join(ROOT, "watchman_seed")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("SEED_DEVICE", "cpu")     # 基准只测 CPU（Pi 无 GPU）


def rss_mib():
    """进程峰值 RSS（MiB）；跨平台：psutil → resource → Win32 API。"""
    try:
        import psutil
        return psutil.Process().memory_info().rss / (1024.0 * 1024.0)
    except Exception:
        pass
    try:
        import resource
        v = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if sys.platform.startswith("linux"):
            return v / 1024.0
        return v / (1024.0 * 1024.0)
    except Exception:
        pass
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            class PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD),
                            ("PageFaultCount", wintypes.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t),
                            ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t),
                            ("PeakPagefileUsage", ctypes.c_size_t)]

            pmc = PMC()
            pmc.cb = ctypes.sizeof(PMC)
            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            for lib, fname in (("psapi", "GetProcessMemoryInfo"),
                               ("kernel32", "K32GetProcessMemoryInfo")):
                try:
                    fn = getattr(getattr(ctypes.windll, lib), fname)
                    fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC),
                                   wintypes.DWORD]
                    fn.restype = wintypes.BOOL
                    if fn(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
                        return pmc.PeakWorkingSetSize / (1024.0 * 1024.0)
                except Exception:
                    continue
        except Exception:
            pass
    return 0.0


def make_amp(rng, win=200, nsub=64):
    return (6.5 + rng.normal(0, 0.2, (win, nsub))).astype(np.float32)


def run_bench(be, name, windows=40, warmup=3):
    amp = make_amp(np.random.default_rng(0))
    for _ in range(warmup):
        be.predict(amp)
    lat = []
    t_all0 = time.perf_counter()
    for _ in range(windows):
        t0 = time.perf_counter()
        be.predict(amp)
        lat.append((time.perf_counter() - t0) * 1000.0)
    total = time.perf_counter() - t_all0
    lat = np.asarray(lat)
    return {
        "name": name,
        "backend": getattr(be, "backend", "?"),
        "ensemble": bool(getattr(be, "ensemble", False)),
        "windows": windows,
        "median_ms": round(float(np.median(lat)), 2),
        "p95_ms": round(float(np.percentile(lat, 95)), 2),
        "min_ms": round(float(lat.min()), 2),
        "throughput": round(windows / total, 1),
        "rss_mib": round(rss_mib(), 1),
        "threads": getattr(be, "threads", None),
        "models": getattr(be, "info", lambda: {})().get("models", []),
    }


def bench_onnx(threads, windows):
    from infer_backend import OnnxBackend
    be = OnnxBackend(threads=threads, verbose=True)
    return run_bench(be, "onnx 单模型（+现场头）", windows)


def bench_torch(threads, windows):
    from infer_backend import TorchBackend
    from seed_core import Watchman
    res = []
    # 单模型（同一骨干，不做集成）作为对照
    try:
        wm1 = Watchman(use_ensemble=False)
        class _B:
            backend = "torch"
            ensemble = False
            def predict(self, amp): return wm1.predict(amp)
            def info(self): return {"models": [f"single:{getattr(wm1, 'arch', '?')}"]}
        _B.threads = threads
        res.append(run_bench(_B(), "torch 单模型", windows))
    except Exception as e:
        print(f"[bench] torch 单模型失败: {e}")
    # 三模型集成
    be = TorchBackend(threads=threads, verbose=True)
    res.append(run_bench(be, "torch 三模型 Ensemble3", windows))
    return res


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="守望性能基准（Pi5 / PC，CPU）")
    ap.add_argument("--backend", choices=["both", "onnx", "torch"], default="both")
    ap.add_argument("--windows", type=int, default=40)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--md-out", default=None, help="把结果追加写入 markdown 文件")
    args = ap.parse_args()

    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    rows = []
    t0 = time.time()
    if args.backend in ("both", "onnx"):
        try:
            rows.append(bench_onnx(args.threads, args.windows))
        except Exception as e:
            print(f"[bench] onnx 失败: {e}")
    if args.backend in ("both", "torch"):
        try:
            rows.extend(bench_torch(args.threads, args.windows))
        except Exception as e:
            print(f"[bench] torch 失败: {e}")
    meta = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "threads": args.threads,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out = {"meta": meta, "rows": rows}
    if args.json:
        print(json.dumps(out, ensure_ascii=False, indent=2))
    else:
        print(f"\n平台: {meta['machine']} / {meta['platform']}")
        print(f"线程: {args.threads}  样本窗: {args.windows}\n")
        print(f"{'后端':<26}{'models':<22}{'中位ms':>8}{'p95ms':>8}{'窗/s':>8}{'RSS MiB':>10}")
        print("-" * 84)
        for r in rows:
            models = ",".join(r.get("models") or [])
            print(f"{r['name']:<26}{models:<22}{r['median_ms']:>8.2f}"
                  f"{r['p95_ms']:>8.2f}{r['throughput']:>8.1f}{r['rss_mib']:>10.1f}")
        print()
    if args.md_out:
        with open(args.md_out, "w", encoding="utf-8") as f:
            f.write("# 守望 · Pi 5 性能基准（bench.py 输出）\n\n")
            f.write(f"- 平台：`{meta['machine']}` / {meta['platform']}\n")
            f.write(f"- 线程：{meta['threads']}（`OMP_NUM_THREADS`）\n")
            f.write(f"- 样本：{args.windows} 窗（[200,64] 原始幅度）\n\n")
            f.write("| 后端 | 模型 | 中位延迟 | p95 | 吞吐 | 峰值 RSS |\n")
            f.write("|---|---|---:|---:|---:|---:|\n")
            for r in rows:
                f.write(f"| {r['name']} | {','.join(r.get('models') or [])} | "
                        f"{r['median_ms']:.2f} ms | {r['p95_ms']:.2f} ms | "
                        f"{r['throughput']:.1f} 窗/s | {r['rss_mib']:.0f} MiB |\n")
        print(f"[bench] 已写入 {args.md_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
