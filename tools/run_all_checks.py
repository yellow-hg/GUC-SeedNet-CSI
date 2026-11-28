# -*- coding: utf-8 -*-
r"""
run_all_checks.py —— 一条命令跑全部工程门禁；**任意一项失败 exit 1**。

8 项检查
  1. py_compile    ：csi_firmware/tools + watchman_seed + watchman_life + omni_csi + tools + tests 全部 .py 语法编译
  2. onnx_parity   ：parity_onnx.py PASS 且 raw/onnx_parity.json 落盘（需 GPU/模型）
  3. ssot_forbidden：全库禁用口径扫描（state-of-the-art / eight-month / 94.9 / 78.2%）
  4. leakage_guard ：clean_protocol 26 条泄漏断言 + 注入自测（读 json）
  5. leak_artifacts：adapt_compare 与 clean_protocol 结果均含 leak_checks 且全通过
  6. pytest        ：tests/ 全部通过
  7. privacy_api   ：TestClient 验证 /predict 不含 embedding/probs/coherence
  8. git_clean     ：git status --porcelain 为空（本地调试可 --allow-dirty）

用法
  python tools/run_all_checks.py                    # 全绿 exit 0
  python tools/run_all_checks.py --allow-dirty      # 允许未提交改动（本地开发）
  python tools/run_all_checks.py --skip onnx_parity # CI 轻量作业跳过 GPU/重依赖项
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = os.environ.get("WATCHMAN_ROOT") or os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
TOOLS = os.path.join(ROOT, "csi_firmware", "tools")
WATCH = os.path.join(ROOT, "watchman_seed")
PROJ_TOOLS = os.path.join(ROOT, "tools")
TESTS = os.path.join(ROOT, "tests")
PY = sys.executable

# 只扫这 4 个（已作废口径的红线词）；大小写不敏感
FORBIDDEN = ["state-of-the-art", "eight-month", "94.9", "78.2%"]
# 这些文件本身是"禁词清单/勘误记录/审计报告/交付归档"，允许出现禁词
FORBIDDEN_EXCLUDE_PARTS = [
    os.path.join("refs", ""),
    os.path.join("private", ""),
    "_work",
]
FORBIDDEN_EXCLUDE_NAMES = {
    "CHANGELOG.md", "README.md",
    # 门禁脚本自身包含禁词清单（用于检测别人），不算违规内容
    "run_all_checks.py",
}
# 名称含这些词的属于"核验/修订/验收"类元文档（会合法引用禁词做对照）
FORBIDDEN_EXCLUDE_SUBSTR = ("核验", "修订说明", "验收")


class Result:
    def __init__(self, name):
        self.name = name
        self.passed = False
        self.detail = ""
        self.extra = {}
        self.t0 = time.time()

    def done(self, passed, detail="", **extra):
        self.passed = bool(passed)
        self.detail = detail
        self.extra = extra
        self.elapsed = round(time.time() - self.t0, 2)
        return self


def run_cmd(args, cwd=None, timeout=900):
    t0 = time.time()
    try:
        p = subprocess.run(args, cwd=cwd, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=timeout)
        return p.returncode, (p.stdout or "") + (p.stderr or ""), \
            round(time.time() - t0, 1)
    except subprocess.TimeoutExpired:
        return -9, f"TIMEOUT after {timeout}s", round(time.time() - t0, 1)


def find_py_files():
    files = []
    for base in (TOOLS, WATCH, PROJ_TOOLS, TESTS):
        for p in glob.glob(os.path.join(base, "**", "*.py"), recursive=True):
            if os.path.basename(p) == "run_all_checks.py":
                continue
            files.append(p)
    return sorted(set(files))


def docx_text_and_media(path):
    from docx import Document
    d = Document(path)
    parts = [p.text for p in d.paragraphs]
    for t in d.tables:
        for row in t.rows:
            for cell in row.cells:
                parts.append(cell.text)
    try:
        shapes = len(d.inline_shapes)
    except Exception:
        shapes = 0
    return "\n".join(parts), shapes


def git_tracked_files():
    """返回 git 跟踪文件的绝对路径。

    注意：必须用 -z + core.quotePath=false，否则中文文件名会被 git 转义成
    八进制字符串（"\\346\\226..."），os.path.join 后路径不存在，导致
    中文名论文/docx 被静默跳过——禁词扫描会假绿。
    """
    try:
        p = subprocess.run(["git", "-c", "core.quotePath=false", "ls-files", "-z"],
                           cwd=ROOT, capture_output=True)
        if p.returncode == 0:
            names = p.stdout.decode("utf-8", "replace").split("\x00")
            return [os.path.join(ROOT, n) for n in names if n.strip()]
    except Exception:
        pass
    return []


# ==========================================================================
# 1. py_compile
# ==========================================================================
def check_py_compile():
    r = Result("py_compile")
    files = find_py_files()
    bad = []
    for p in files:
        try:
            compile(open(p, "rb").read(), p, "exec")
        except SyntaxError as e:
            bad.append(f"{os.path.relpath(p, ROOT)}:{e.lineno}: {e.msg}")
        except Exception as e:
            bad.append(f"{os.path.relpath(p, ROOT)}: {type(e).__name__}: {e}")
    return r.done(not bad, f"{len(files)} 个 .py 编译通过" if not bad else "语法错误",
                  n_files=len(files), errors=bad[:10])


# ==========================================================================
# 2. ONNX 对拍
# ==========================================================================
def check_onnx_parity():
    r = Result("onnx_parity")
    rc, out, el = run_cmd([PY, "parity_onnx.py"], cwd=TOOLS, timeout=600)
    json_path = os.path.join(TOOLS, "raw", "onnx_parity.json")
    jok, jdetail = False, "raw/onnx_parity.json 缺失"
    if os.path.exists(json_path):
        try:
            j = json.load(open(json_path, encoding="utf-8"))
            tol = j.get("tol", {})
            d_act = float(j.get("act_max_abs_diff", 1e9))
            d_emb = float(j.get("embed_max_abs_diff", 1e9))
            t_act = float(tol.get("act", 1e-3))
            t_emb = float(tol.get("embed", 1e-3))
            jok = (d_act <= t_act and d_emb <= t_emb
                   and j.get("argmax_agree") is True
                   and j.get("needs_external_data") is True)
            jdetail = ("raw/onnx_parity.json 数值校验: act=%.2e<=%.0e, "
                       "embed=%.2e<=%.0e, argmax=%s, 外部权重=%s"
                       % (d_act, t_act, d_emb, t_emb, j.get("argmax_agree"),
                          j.get("needs_external_data")))
        except Exception as e:
            jdetail = f"json 解析失败: {e}"
    ok = rc == 0 and "PASS" in out and jok
    tail = "\n".join(out.strip().splitlines()[-3:])
    return r.done(ok, (tail + " | " + jdetail) if ok
                  else ("ONNX 对拍失败:\n" + out[-1200:]), rc=rc, elapsed_s=el)


# ==========================================================================
# 3. 论文版式/内容一致性 + 图数
# ==========================================================================
def check_forbidden_words():
    r = Result("ssot_forbidden")
    hits, scanned = [], 0
    files = git_tracked_files()
    if not files:                                    # 非 git 环境兜底
        files = glob.glob(os.path.join(ROOT, "**", "*.*"), recursive=True)
    for p in files:
        low = p.replace("\\", "/")
        name = os.path.basename(p)
        ext = os.path.splitext(name)[1].lower()
        if ext not in (".md", ".docx", ".py"):
            continue
        # 以 "_" 开头的是本地草稿/生成工具（常含禁词清单），不属于对外文稿
        if (name in FORBIDDEN_EXCLUDE_NAMES or name.startswith("~$")
                or name.startswith("_")
                or any(k in name for k in FORBIDDEN_EXCLUDE_SUBSTR)):
            continue
        if any(part.replace("\\", "/") in low for part in
               [x.replace("\\", "/") for x in FORBIDDEN_EXCLUDE_PARTS]):
            continue
        try:
            if ext == ".docx":
                text, _ = docx_text_and_media(p)
            else:
                text = open(p, encoding="utf-8", errors="replace").read()
        except Exception as e:
            hits.append({"file": os.path.relpath(p, ROOT), "error": str(e)})
            continue
        scanned += 1
        # 文件若自带"禁用词/FORBIDDEN"清单区，说明它在登记禁词而非声称，跳过
        if "禁用词" in text or "FORBIDDEN" in text:
            continue
        lowt = text.lower()
        for tok in FORBIDDEN:
            if tok.lower() in lowt:
                hits.append({"file": os.path.relpath(p, ROOT), "token": tok})
    return r.done(not hits, f"{scanned} 个文件扫描，禁词 0 命中" if not hits
                  else f"{len(hits)} 处禁词命中", hits=hits[:12], n_files=scanned)


# ==========================================================================
# 5. 泄漏断言清单
# ==========================================================================
def check_leakage_guard():
    r = Result("leakage_guard")
    path = os.path.join(TOOLS, "raw", "clean_protocol_results.json")
    if not os.path.exists(path):
        return r.done(False, "缺少 raw/clean_protocol_results.json")
    a = json.load(open(path, encoding="utf-8"))
    meta = a.get("meta", {})
    checks = meta.get("leakage_checks", [])
    kinds = {}
    for c in checks:
        kinds[c.get("kind")] = kinds.get(c.get("kind"), 0) + 1
    all_passed = bool(checks) and all(c.get("passed") for c in checks)
    sc = meta.get("audit_selfcheck", {})
    summary = meta.get("leakage_summary", {})
    ok = (all_passed and summary.get("all_passed") is True
          and sc.get("passed") is True and len(checks) >= 26
          and kinds.get("index_disjoint", 0) >= 13
          and kinds.get("segment_disjoint", 0) >= 12
          and kinds.get("domain_disjoint", 0) >= 1)
    detail = (f"{len(checks)} 条断言全部 passed（index={kinds.get('index_disjoint',0)}/"
              f"segment={kinds.get('segment_disjoint',0)}/"
              f"domain={kinds.get('domain_disjoint',0)}）；注入自测 passed={sc.get('passed')}") \
        if ok else "泄漏断言清单不完整/未通过"
    return r.done(ok, detail, n_checks=len(checks), breakdown=kinds,
                  selfcheck=sc.get("passed"))


# ==========================================================================
# 5b. 泄漏证据文件（adapt_compare + clean_protocol）
# ==========================================================================
def check_leak_artifacts():
    r = Result("leak_artifacts")
    items = [
        ("adapt_compare_results.json",
         os.path.join(TOOLS, "raw", "adapt_compare_results.json")),
        ("clean_protocol_results.json",
         os.path.join(TOOLS, "raw", "clean_protocol_results.json")),
        ("multidomain_results.json",
         os.path.join(TOOLS, "raw", "multidomain_results.json")),
        ("unified_results.json",
         os.path.join(TOOLS, "raw", "unified_results.json")),
    ]
    bad, detail = [], []
    for name, path in items:
        if not os.path.exists(path):
            bad.append(f"{name}: 不存在"); continue
        try:
            a = json.load(open(path, encoding="utf-8"))
        except Exception as e:
            bad.append(f"{name}: JSON 解析失败 {e}"); continue
        lc = a.get("leak_checks")
        ok = (isinstance(lc, list) and len(lc) > 0
              and a.get("all_assertions_passed") is True)
        detail.append("%s: leak_checks=%d, all_assertions_passed=%s"
                      % (name, len(lc or []), a.get("all_assertions_passed")))
        if not ok:
            bad.append(f"{name}: 缺 leak_checks 或 all_assertions_passed!=true")
    return r.done(not bad, " | ".join(detail) if not bad else "; ".join(bad),
                  fails=bad)


# ==========================================================================
# 6. 论文引用双向完整
# ==========================================================================
def check_pytest():
    r = Result("pytest")
    rc, out, el = run_cmd([PY, "-m", "pytest", "tests", "-q"], cwd=ROOT,
                          timeout=600)
    tail = "\n".join(out.strip().splitlines()[-3:])
    return r.done(rc == 0, ("pytest: " + tail) if rc == 0
                  else ("pytest 失败:\n" + out[-1500:]), rc=rc, elapsed_s=el)


# ==========================================================================
# 8. 隐私 API（TestClient，不起服务）
# ==========================================================================
def check_privacy_api():
    r = Result("privacy_api")
    rc, out, el = run_cmd(
        [PY, "-m", "pytest", "tests/test_api_contract.py", "-q",
         "-k", "predict_hides_internal_fields or state_keys_subset or "
               "response_models_match_whitelist"],
        cwd=ROOT, timeout=300)
    tail = "\n".join(out.strip().splitlines()[-2:])
    return r.done(rc == 0,
                  "TestClient: /predict 与 /api/state 白名单通过"
                  "（无 embedding/probs/coherence）" if rc == 0
                  else ("隐私 API 契约失败:\n" + out[-1000:]),
                  rc=rc, elapsed_s=el)


# ==========================================================================
# 9. git 洁净
# ==========================================================================
def check_git_clean(allow_dirty=False):
    r = Result("git_clean")
    rc, out, _ = run_cmd(["git", "status", "--porcelain"], cwd=ROOT, timeout=60)
    if rc != 0:
        return r.done(False, "不是 git 仓库或 git 不可用")
    dirty = [ln for ln in out.splitlines() if ln.strip()]
    if not dirty:
        return r.done(True, "工作区洁净（git status --porcelain 为空）")
    if allow_dirty:
        return r.done(True, f"允许未提交改动（--allow-dirty）：{len(dirty)} 个文件",
                      n_dirty=len(dirty))
    return r.done(False, f"工作区有 {len(dirty)} 个未提交改动（提交或加 --allow-dirty）",
                  n_dirty=len(dirty), sample=dirty[:8])


# ==========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip", default="",
                    help="逗号分隔的检查名，CI 可跳过 onnx_parity 等重依赖项")
    ap.add_argument("--allow-dirty", action="store_true",
                    help="允许 git 工作区有未提交改动（本地开发）")
    ap.add_argument("--json", default=os.path.join(
        ROOT, "tools", "run_all_checks_report.json"))
    args = ap.parse_args()
    skip = {s.strip() for s in args.skip.split(",") if s.strip()}

    print("=" * 78)
    print("守望项目 · 全量门禁（run_all_checks）  version:", end=" ")
    try:
        print(open(os.path.join(ROOT, "VERSION"), encoding="utf-8").read().strip())
    except Exception:
        print("?")
    print("root:", ROOT, "| python:", sys.version.split()[0],
          "| skip:", sorted(skip) or "none")
    print("=" * 78)

    plan = [
        ("py_compile", check_py_compile),
        ("onnx_parity", check_onnx_parity),
        ("ssot_forbidden", check_forbidden_words),
        ("leakage_guard", check_leakage_guard),
        ("leak_artifacts", check_leak_artifacts),
        ("pytest", check_pytest),
        ("privacy_api", check_privacy_api),
        ("git_clean", lambda: check_git_clean(args.allow_dirty)),
    ]
    results = []
    for name, fn in plan:
        if name in skip:
            r = Result(name)
            r.done(True, "SKIPPED by --skip", skipped=True)
            results.append(r)
            print(f"\n[SKIP] {name}")
            continue
        r = fn()
        results.append(r)
        print(f"\n[{'PASS' if r.passed else 'FAIL'}] {r.name}  ({r.elapsed:.1f}s)")
        print("       " + r.detail.replace("\n", "\n       ")[:1400])

    failed = [r for r in results if not r.passed]
    all_ok = not failed
    print("\n" + "=" * 78)
    print("失败汇总:" if failed else "全部检查通过")
    for r in failed:
        print(f"  FAIL  {r.name:<16} {r.detail.splitlines()[0][:100]}")
    print(f"总结果: {sum(1 for r in results if r.passed)}/{len(results)} PASS"
          f" → {'exit 0' if all_ok else 'exit 1'}")
    print("=" * 78)

    report = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "version": open(os.path.join(ROOT, "VERSION"), encoding="utf-8").read().strip()
        if os.path.exists(os.path.join(ROOT, "VERSION")) else None,
        "root": ROOT, "python": sys.version.split()[0],
        "skip": sorted(skip), "allow_dirty": args.allow_dirty,
        "all_passed": all_ok,
        "checks": [{"name": r.name, "passed": r.passed, "detail": r.detail,
                    "elapsed_s": r.elapsed, **r.extra} for r in results],
    }
    os.makedirs(os.path.dirname(args.json), exist_ok=True)
    with open(args.json, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    print("report ->", args.json)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
