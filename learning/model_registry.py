# -*- coding: utf-8 -*-
"""model_registry.py —— 模型注册表 + 一键回滚。

data/model_registry.json:
  {"current": "v3", "versions": [{"version","created","path","source","metrics","data_n"}]}
保留最近 N=3 个版本。回滚只切换 current，不删除文件。
"""
from __future__ import annotations

import argparse
import shutil

from common import CFG, DATA, MODELS, ensure_dirs, log, read_json, today, write_json

REG = DATA / "model_registry.json"


def load() -> dict:
    return read_json(REG, {"current": None, "versions": []}) or {"current": None, "versions": []}


def save(reg: dict):
    reg["versions"] = reg.get("versions", [])[-CFG["keep_versions"]:]
    write_json(REG, reg)


def current() -> str | None:
    return load().get("current")


def add(version: str, path: str, metrics: dict, source: str = "candidate",
        data_n: int = 0, make_current: bool = False):
    ensure_dirs()
    reg = load()
    dst = MODELS / f"{version}.npz"
    if path and path != str(dst):
        shutil.copyfile(path, dst)
    reg["versions"] = [v for v in reg.get("versions", []) if v["version"] != version]
    reg["versions"].append({"version": version, "created": today(), "path": str(dst),
                            "source": source, "metrics": metrics, "data_n": data_n})
    if make_current:
        reg["current"] = version
    save(reg)
    log(f"registry add {version} (current={reg.get('current')})")
    return reg


def rollback(steps: int = 1) -> str | None:
    reg = load()
    vs = reg.get("versions", [])
    if not vs:
        log("no versions"); return None
    cur = reg.get("current")
    idx = next((i for i, v in enumerate(vs) if v["version"] == cur), len(vs) - 1)
    tgt = max(0, idx - max(1, steps))
    reg["current"] = vs[tgt]["version"]
    save(reg)
    log(f"rollback {cur} -> {reg['current']}")
    return reg["current"]


def main(argv=None):
    ap = argparse.ArgumentParser(description="模型注册表")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--current", action="store_true")
    ap.add_argument("--add", nargs=2, metavar=("VERSION", "PATH"))
    ap.add_argument("--metrics", help="JSON 字符串")
    ap.add_argument("--rollback", nargs="?", const=1, type=int)
    a = ap.parse_args(argv)
    reg = load()
    if a.list:
        print(__import__("json").dumps(reg, ensure_ascii=False, indent=2)); return 0
    if a.current:
        print(reg.get("current")); return 0
    if a.add:
        import json
        m = json.loads(a.metrics) if a.metrics else {}
        add(a.add[0], a.add[1], m); return 0
    if a.rollback is not None:
        return 0 if rollback(a.rollback) else 1
    ap.print_help(); return 2


if __name__ == "__main__":
    raise SystemExit(main())
