# -*- coding: utf-8 -*-
r"""守望 Seed 平台自测：模型推理 → 向量库 kNN → 见证链 → 漂移检测

幂等：每次运行都在系统临时目录下新建独立的 sqlite 见证链库与向量库，
      运行结束自动删除（--keep 可保留现场），不再读写
      data/selftest_chain.db、data/selftest_vectors.npz，
      因此可反复运行、结果一致。

退出码：6 个测试项全部 PASS → 0；任意一项 FAIL → 1。
"""
import os
import sys
import json
import shutil
import sqlite3
import tempfile
import traceback
import unicodedata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from seed_core import (Watchman, WitnessChain, VectorStore, UNIFIED_CN,
                       MODEL_PATH)

# 管道/重定向时 Windows 下 Python 默认用 GBK，统一成 UTF-8 便于日志落盘比对
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

RESULTS = []          # [(序号, 名称, ok, 说明)]
SEP = "=" * 78


def _disp_len(s: str) -> int:
    """按显示宽度计算字符串长度（CJK 算 2 列），用于对齐表格。"""
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s)


def _pad(s: str, width: int) -> str:
    return s + " " * max(0, width - _disp_len(s))


def record(no: int, name: str, ok: bool, detail: str = "") -> bool:
    ok = bool(ok)
    RESULTS.append((no, name, ok, detail))
    print(f"  [{no}] → {'PASS' if ok else 'FAIL'}   {detail}")
    return ok


def synth(rng, amp_base, T=200, K=64):
    """合成窗：基座幅度 + 时间正弦扰动 + 噪声（模拟有人/无人）"""
    t = np.arange(T)
    pert = 0.3 * np.sin(2 * np.pi * t / 25)[:, None]
    return (amp_base + pert + rng.normal(0, 0.15, (T, K))).astype(np.float32)


def run_checks(work_dir):
    """执行 6 个测试项；任何一项抛异常都只记为 FAIL，不影响其余项。"""
    db_path = os.path.join(work_dir, "selftest_chain.db")
    vec_path = os.path.join(work_dir, "selftest_vectors.npz")

    rng = np.random.default_rng(0)
    w_person = synth(rng, 6.5)      # 有人幅度 5.5~7.6
    w_empty = synth(rng, 9.25)      # 空房间幅度 9.15~9.35

    # ---------------- [1] 模型加载 ----------------
    wm = None
    try:
        wm = Watchman(MODEL_PATH)
        ok = wm.net is not None and float(wm.T) > 0
        detail = (f"模型={os.path.basename(MODEL_PATH)} 设备={wm.dev} "
                  f"T={float(wm.T):.2f} arch={wm.arch}")
    except Exception as e:
        ok, detail = False, f"{type(e).__name__}: {e}"
        traceback.print_exc()
    record(1, "模型加载", ok, detail)

    # ---------------- [2] 存在闸门 + 动作推理 ----------------
    r_person = r_empty = None
    try:
        r_person = wm.predict(w_person)
        r_empty = wm.predict(w_empty)
        for name, r in (("有人窗", r_person), ("空房间窗", r_empty)):
            print(f"    {name}: presence={r['presence']}  ratio={r['ratio']}  "
                  f"动作={r['activity']}({r['conf']:.2f})  "
                  f"跌倒告警={r['fall_alarm']}  嵌入维度={len(r['embedding'])}")
        ok = (r_person["presence"] is True
              and r_empty["presence"] is False
              and r_person["activity"] in UNIFIED_CN
              and r_empty["activity"] in UNIFIED_CN
              and len(r_person["embedding"]) == len(r_empty["embedding"]) > 0)
        detail = (f"有人 presence={r_person['presence']} 空房 presence={r_empty['presence']} "
                  f"嵌入维={len(r_person['embedding'])}")
    except Exception as e:
        ok, detail = False, f"{type(e).__name__}: {e}"
        traceback.print_exc()
    record(2, "存在闸门 + 动作推理", ok, detail)

    # ---------------- [3] 向量库入库 + kNN ----------------
    store = None
    try:
        store = VectorStore(vec_path)
        vid = store.add(r_person["embedding"], "有人-测试")
        vid2 = store.add(r_empty["embedding"], "基线")
        hits = store.search(r_person["embedding"], k=2)
        print(f"    入库 id={vid},{vid2}  检索 top1={hits[0]['label']} "
              f"score={hits[0]['score']:.3f}")
        ok = (vid == 0 and vid2 == 1 and store.count() == 2
              and bool(hits) and hits[0]["label"] == "有人-测试"
              and hits[0]["score"] > 0.99)
        detail = (f"count={store.count()} top1={hits[0]['label']} "
                  f"score={hits[0]['score']:.4f}")
    except Exception as e:
        ok, detail = False, f"{type(e).__name__}: {e}"
        traceback.print_exc()
    record(3, "向量库入库 + kNN", ok, detail)

    # ---------------- [4] 漂移检测 ----------------
    try:
        d = store.drift(r_person["embedding"])
        print(f"    有人窗 vs 基线: {d}")
        ok = (d.get("calibrated") is True
              and 0.0 <= float(d.get("cos_to_baseline", -2.0)) <= 1.0 + 1e-6)
        detail = (f"calibrated={d.get('calibrated')} "
                  f"cos={float(d.get('cos_to_baseline', float('nan'))):.6f}")
    except Exception as e:
        ok, detail = False, f"{type(e).__name__}: {e}"
        traceback.print_exc()
    record(4, "漂移检测", ok, detail)

    # ---------------- [5] 见证链 + 篡改检测 ----------------
    try:
        chain = WitnessChain(db=db_path)
        for kind, note in (("predict", "测试事件1"), ("calibration", "基线入库"),
                           ("predict", "测试事件2")):
            chain.add(kind, {"note": note})
        v = chain.verify()
        # head 哈希前缀含真实时间戳（每次运行不同），不打印，保证两次输出可逐字节比对
        print(f"    校验: ok={v['ok']}  长度={v['length']}")
        chain.add("tamper_test", {"note": "篡改演练（手工改库）"})
        con = sqlite3.connect(chain.db)
        con.execute("UPDATE events SET payload='{}' WHERE id=1")
        con.commit()
        con.close()
        v2 = chain.verify()
        print(f"    篡改后校验: ok={v2['ok']}  first_bad_id={v2['first_bad_id']}")
        ok = (v["ok"] is True and v["length"] == 3
              and v2["ok"] is False and v2["first_bad_id"] == 1)
        detail = (f"写入后 ok={v['ok']} 长度={v['length']}；"
                  f"篡改后 ok={v2['ok']} first_bad_id={v2['first_bad_id']}")
    except Exception as e:
        ok, detail = False, f"{type(e).__name__}: {e}"
        traceback.print_exc()
    record(5, "见证链 + 篡改检测", ok, detail)

    # ---------------- [6] 三层异构路由 ----------------
    def _route_ok(r):
        """DualWatchman.predict 的 final_activity 契约（seed_core.py:278-282）：
        拒识 → "不确定"；未拒识但无人 → "无人"；否则必须是 9 类之一。"""
        if r.get("abstain"):
            return r["final_activity"] == "不确定"
        if not r.get("presence", True):
            return r["final_activity"] == "无人"
        return r["final_activity"] in UNIFIED_CN

    try:
        from seed_core import DualWatchman
        dw = DualWatchman()
        r6 = dw.predict(w_person)
        print(f"    有人窗: final={r6['final_activity']}  一致={r6['agreement']}  "
              f"交叉置信={r6['cross_conf']:.2f}  跌倒={r6['fall_state']}  "
              f"拒识={r6.get('abstain')}")
        r6e = dw.predict(w_empty)
        print(f"    空房间: final={r6e['final_activity']}  一致={r6e['agreement']}  "
              f"存在={r6e['presence']}  拒识={r6e.get('abstain')}")
        ok = (_route_ok(r6) and _route_ok(r6e)
              and r6["fall_state"] in ("CONFIRMED", "WATCH", "NONE")
              and isinstance(r6["agreement"], bool)
              and 0.0 <= float(r6["cross_conf"]) <= 1.0
              and "presence" in r6e)
        detail = (f"final={r6['final_activity']}/{r6e['final_activity']} "
                  f"跌倒={r6['fall_state']} 一致={r6['agreement']} "
                  f"交叉置信={r6['cross_conf']:.2f}")
    except Exception as e:
        ok, detail = False, f"{type(e).__name__}: {e}"
        traceback.print_exc()
    record(6, "三层异构路由", ok, detail)


def main() -> int:
    keep = "--keep" in sys.argv[1:]
    print(SEP)
    print("守望 Seed 平台自测（幂等版：库文件建在临时目录，运行完自动清理）")
    print(SEP)

    work = tempfile.mkdtemp(prefix="watchman_selftest_")
    try:
        if keep:
            print(f"临时库目录: {work}")
        run_checks(work)
    finally:
        if keep:
            print(f"\n[--keep] 现场保留在: {work}")
        else:
            shutil.rmtree(work, ignore_errors=True)

    # ---------------- PASS/FAIL 汇总表 ----------------
    print()
    print(SEP)
    print("自测结果汇总")
    print(SEP)
    print(f"{_pad('序号', 6)}{_pad('测试项', 24)}{_pad('结果', 8)}说明")
    print("-" * 78)
    for no, name, ok, detail in RESULTS:
        print(f"{_pad(f'[{no}]', 6)}{_pad(name, 24)}"
              f"{_pad('PASS' if ok else 'FAIL', 8)}{detail}")
    print("-" * 78)
    passed = sum(1 for _n, _name, ok, _d in RESULTS if ok)
    total = len(RESULTS)
    all_ok = passed == total == 6
    if all_ok:
        print(f"结论: 全部 {total} 项 PASS —— 自测通过，全部组件工作正常")
    else:
        failed = "、".join(f"[{no}]{name}" for no, name, ok, _d in RESULTS if not ok)
        print(f"结论: {passed}/{total} 项 PASS，{total - passed} 项 FAIL —— 自测存在异常")
        print(f"      失败项: {failed}")
    print(f"退出码: {0 if all_ok else 1}")
    print(SEP)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
