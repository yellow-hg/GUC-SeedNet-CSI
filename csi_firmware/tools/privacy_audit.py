# -*- coding: utf-8 -*-
"""privacy_audit.py —— 从代码与数据字典抽取「输出面」字段，生成可复算的隐私矩阵。

用途：让论文 P1/P4 的「表 A · 输出面」不再手写，而是由本脚本从
  - watchman_seed/seed_core.py   （predict() 返回 dict 的键）
  - watchman_seed/seed_mcp.py    （MCP sense_window 对外暴露的键）
  - watchman_seed/seed_api.py    （REST 端点是否 return r / 写入 live_state）
  - csi_firmware/DATA_DICTIONARY.md（采集面字段）
抽取后导出 csi_firmware/tools/raw/privacy_audit.json。

只读源码，只写一个 JSON；不导入、不运行被测系统。
"""
import ast
import argparse
import glob
import json
import math
import os
import re
import sqlite3
import sys
import time
import zipfile

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = os.environ.get("WATCHMAN_ROOT", r"F:\newwork")
SEED = os.path.join(ROOT, "watchman_seed")
CORE = os.path.join(SEED, "seed_core.py")
MCP = os.path.join(SEED, "seed_mcp.py")
API = os.path.join(SEED, "seed_api.py")
DICT_MD = os.path.join(ROOT, "csi_firmware", "DATA_DICTIONARY.md")
OUT = os.path.join(ROOT, "csi_firmware", "tools", "raw", "privacy_audit.json")
RAW = os.path.join(ROOT, "csi_firmware", "tools", "raw")
WATCH = os.path.join(ROOT, "watchman_seed")
DELIVERY = os.path.join(ROOT, "交付压缩包")
TABLE_MD = os.path.join(ROOT, "figures", "tab_privacy_matrix.md")
TABLE_MD_ALT = os.path.join(ROOT, "figures", "tab_privacy_matrix.md")

REDLINE_PHRASE = "本文未做重识别攻击实验，故不作安全性结论"
REDLINE_BANNED = ["无法反推", "不可能被反推", "绝对安全", "无隐私风险",
                  "零隐私风险", "不可反推"]

# 输出字段属性（信息量 / 可反推性 / 上云）。键 = FIELD_MAP 的 code_key。
FIELD_ATTRS = {
    "presence": dict(bits=1, identity="低：布尔值，非身份载体",
                     pose="无（二值）",
                     cloud="否（本机 REST/MCP；MQTT 语义实体需显式 --broker）"),
    "activity": dict(bits=round(math.log2(9), 3),
                     identity="低：动作类别，不含身份",
                     pose="粗粒度：9 类动作即姿态类别（不可重建姿态）",
                     cloud="否（本机；MQTT/微信仅传语义枚举，需显式配置）"),
    "conf": dict(bits=32, identity="低：标量置信度", pose="无",
                 cloud="否（本机；微信跌倒文本可选含 conf）"),
    "amp_mean": dict(bits=32,
                     identity="中：连续标量，可承载环境/距离信息（未做攻击实验，不作安全性结论）",
                     pose="无", cloud="否（仅本机 REST / live_state.json）"),
    "ratio": dict(bits=32,
                  identity="中：与空场基线的比值，可作环境指纹（未做攻击实验，不作安全性结论）",
                  pose="无", cloud="否（仅本机）"),
    "drift": dict(bits=32,
                  identity="中：与基线向量的距离，属环境指纹类统计量（未做攻击实验，不作安全性结论）",
                  pose="无", cloud="否（本机；MQTT 可发布 drift，需 --broker）"),
    "embedding": dict(bits=128 * 32,
                      identity="高：128 维连续嵌入，理论上具备承载个体差异的容量；"
                               + REDLINE_PHRASE,
                      pose="可能：嵌入含动作形态信息；未做重建/反演实验，不作结论",
                      cloud="否（本机 REST /search 与本地向量库；不入链、不上 MQTT）"),
    "hash": dict(bits=256, identity="低：哈希链仅防篡改，不含生物特征",
                 pose="无", cloud="否（本地 sqlite）"),
    "kind": dict(bits=round(math.log2(6), 3), identity="低", pose="低",
                 cloud="否（本地 sqlite）"),
    "ts": dict(bits=26, identity="低：时间戳", pose="无",
               cloud="否（随事件本地存储）"),
    "csi": dict(bits=200 * 64 * 32, identity="高：原始 CSI 窗含环境/人体信息",
                pose="可能（需成像/反演攻击，本文未做）",
                cloud="否（仅本地采集目录；不对外输出）"),
    "camera": dict(bits=None, identity="直接可识别（人脸）",
                   pose="直接可识别", cloud="否（已隔离至 private/，不入交付包）"),
    "face": dict(bits=None, identity="直接可识别（人脸）",
                 pose="直接可识别", cloud="否（已隔离至 private/）"),
    "image": dict(bits=None, identity="直接可识别（人脸）",
                  pose="直接可识别", cloud="否（已隔离至 private/）"),
}


def scan_capture_surface():
    """采集面：文件系统实测（CSI 原始 CSV / 人脸 JPG / 配对数组 / 交付包）。"""
    def stat(patterns, base):
        files = []
        for pat in patterns:
            files += glob.glob(os.path.join(base, pat), recursive=True)
        files = [f for f in files if os.path.isfile(f)]
        return len(files), sum(os.path.getsize(f) for f in files)

    csv_n, csv_b = stat(["p1_*.csv", "p2_*.csv"], RAW)
    jpg_n, jpg_b = stat(["**/*.jpg", "**/*.jpeg"], RAW)
    npz_n, npz_b = stat(["**/*.npz"], RAW)
    priv = os.path.join(ROOT, "private", "face_pairs")
    p_jpg_n, p_jpg_b = stat(["**/*.jpg", "**/*.jpeg"], priv)
    p_npz_n, p_npz_b = stat(["**/*.npz"], priv)
    p_npy_n, p_npy_b = stat(["**/*.npy"], priv)

    delivery = []
    for z in sorted(glob.glob(os.path.join(DELIVERY, "*.zip"))):
        try:
            with zipfile.ZipFile(z) as zf:
                names = [n for n in zf.namelist() if not n.endswith("/")]
            ext = {}
            for n in names:
                e = os.path.splitext(n)[1].lower()
                ext[e] = ext.get(e, 0) + 1
            delivery.append({"zip": os.path.basename(z), "entries": len(names),
                             "jpg": ext.get(".jpg", 0) + ext.get(".jpeg", 0),
                             "csv": ext.get(".csv", 0),
                             "npz": ext.get(".npz", 0),
                             "png": ext.get(".png", 0)})
        except Exception as e:
            delivery.append({"zip": os.path.basename(z), "error": str(e)})

    docx_media = []
    for p in sorted(glob.glob(os.path.join(ROOT, "docs", "*.docx"))):
        if os.path.basename(p).startswith("~$"):
            continue
        try:
            with zipfile.ZipFile(p) as zf:
                media = [n for n in zf.namelist() if n.startswith("word/media/")]
            docx_media.append({
                "docx": os.path.basename(p), "media": len(media),
                "jpg": sum(1 for n in media if n.lower().endswith((".jpg", ".jpeg"))),
                "png": sum(1 for n in media if n.lower().endswith(".png")),
            })
        except Exception as e:
            docx_media.append({"docx": os.path.basename(p), "error": str(e)})

    chain = {"exists": False}
    db = os.path.join(WATCH, "data", "chain.db")
    if os.path.exists(db):
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            kinds = dict(con.execute(
                "SELECT kind, COUNT(*) FROM events GROUP BY kind").fetchall())
            chain = {"exists": True, "rows": sum(kinds.values()), "kinds": kinds}
        finally:
            con.close()

    return {
        "csi_raw_csv": {"retained": csv_n > 0, "count": csv_n, "bytes": csv_b,
                        "location": "csi_firmware/tools/raw",
                        "in_delivery_zip": any(d.get("csv", 0) > 0 for d in delivery),
                        "delivery_zip_with_csv": [d["zip"] for d in delivery
                                                  if d.get("csv", 0) > 0]},
        "camera_frames_jpg": {"retained": (p_jpg_n + jpg_n) > 0,
                              "count_private": p_jpg_n, "count_in_tools_raw": jpg_n,
                              "bytes_private": p_jpg_b,
                              "location": "private/face_pairs",
                              "in_delivery_zip": any(d.get("jpg", 0) > 0 for d in delivery),
                              "in_docx": sum(m.get("jpg", 0) for m in docx_media)},
        "face_paired_arrays": {"retained": (p_npz_n + p_npy_n) > 0,
                               "npz": p_npz_n, "npy": p_npy_n,
                               "bytes": p_npz_b + p_npy_b,
                               "location": "private/face_pairs"},
        "raw_residual_risk": {
            "jpg_in_tools_raw": jpg_n, "npz_in_tools_raw": npz_n,
            "next_collection_scripts": [
                "auto_record.py:30 -> tools/raw/auto",
                "instruct_gui.py:46 -> tools/raw/instruct",
                "cam_csi_pairs.py:28 -> tools/raw/campairs",
                "monitor_all.py:49 -> tools/raw/labeled"],
        },
        "delivery_packages": delivery,
        "docx_media": docx_media,
        "chain_db": chain,
        "live_state_keys": _live_state_keys(),
        "mqtt_optional": _grep(WATCH + r"\mqtt_bridge.py", r"mqtt\.publish"),
        "notify_optional": _grep(WATCH + r"\notify.py", r"urlopen"),
        "notify_config_exists": os.path.exists(
            os.path.join(WATCH, "notify_config.json")),
    }


def _live_state_keys():
    p = os.path.join(WATCH, "data", "live_state.json")
    if not os.path.exists(p):
        return {"exists": False}
    d = json.load(open(p, encoding="utf-8"))
    return {"exists": True, "has_embedding": "embedding" in d,
            "embedding_dim": len(d.get("embedding", [])) if "embedding" in d else 0,
            "has_probs": "probs" in d,
            "keys": sorted(d.keys())}


def _grep(path, pattern):
    if not os.path.exists(path):
        return []
    out = []
    for i, line in enumerate(open(path, encoding="utf-8",
                                  errors="replace").read().splitlines(), 1):
        if re.search(pattern, line):
            out.append({"file": os.path.basename(path), "line": i,
                        "code": line.strip()[:120]})
    return out


def inference_assessment(cap):
    return {
        "embedding_dim": cap["live_state_keys"].get("embedding_dim", 0) or 128,
        "attack_experiments_run": False,
        "qualitative": (
            "128 维连续嵌入（L2 归一化）具备承载个体差异的容量：同一受试者的嵌入在余弦"
            "空间可形成紧凑簇，不同受试者/环境可分离，因此理论上可被用于指纹式重识别。"
            + REDLINE_PHRASE + "。"),
        "per_field": {
            "presence_activity_conf": "低维标量/枚举，非身份载体；" + REDLINE_PHRASE + "。",
            "amp_mean_ratio_drift": "与环境距离/摆放强相关的连续统计量，可能构成环境指纹；"
                                    + REDLINE_PHRASE + "。",
            "embedding_vector_store": "128 维嵌入 + 标签 + 时间是信息量最大的输出面；"
                                      + REDLINE_PHRASE + "。",
            "chain_db": "仅含动作/置信/模型名，不含原始 CSI 与嵌入；" + REDLINE_PHRASE + "。",
        },
    }


def red_lines():
    return {
        "required_phrase": REDLINE_PHRASE,
        "forbidden_phrases": REDLINE_BANNED,
        "rules": [
            "不写无法反推/不可能被反推/绝对安全等绝对结论；",
            "可反推性结论一律限定为本文未做重识别攻击实验，故不作安全性结论；",
            "未观察到攻击不等于没有风险；数字只来自实测扫描。",
        ],
    }


def check_table():
    """校验论文用表：存在、含免责句、不含绝对结论、数值与实测一致。"""
    if not os.path.exists(TABLE_MD):
        return {"passed": False, "reason": "表不存在: " + TABLE_MD}
    s = open(TABLE_MD, encoding="utf-8").read()
    banned = [b for b in REDLINE_BANNED if b in s]
    cap = scan_capture_surface()
    checks = {
        "exists": True,
        "required_phrase_present": REDLINE_PHRASE in s or "未做重识别" in s,
        "banned_absent": not banned,
        "banned_hits": banned,
        "mentions_private_dir": "private" in s,
        # 表里若声称交付包不含 CSI，则与实测矛盾（完整版 v1.0 含 540 CSV）
        "claims_csi_not_in_delivery": ("❌ 否" in s and "CSI" in s and
                                       "交付包" in s),
        "actual_csi_in_delivery": cap["csi_raw_csv"]["in_delivery_zip"],
    }
    checks["factual_conflict"] = (checks["claims_csi_not_in_delivery"]
                                  and checks["actual_csi_in_delivery"])
    checks["passed"] = (checks["exists"] and checks["required_phrase_present"]
                        and checks["banned_absent"] and not checks["factual_conflict"])
    return checks

# 表 A 的字段 -> 代码中可能对应的键（顺序即优先级）
FIELD_MAP = [
    ("presence（有人/无人）", ["presence"]),
    ("动作类别（9 类）", ["activity", "final_activity"]),
    ("置信度 conf", ["conf"]),
    ("幅度均值 amp_mean", ["amp_mean"]),
    ("幅度比值 ratio", ["ratio"]),
    ("漂移 drift", ["drift"]),
    ("128 维嵌入", ["embedding"]),
    ("见证链条目", ["hash", "kind", "ts"]),
    ("原始 CSI 幅度窗", ["csi", "amp_window", "window"]),
    ("摄像头画面 / 人脸", ["camera", "face", "image"]),
]


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def dict_keys_from_assign(tree, names=("r", "rp", "rc", "out", "res")):
    """收集 predict() 内赋给 r= {...} 的字符串键。"""
    keys = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id in names:
                    for k in node.value.keys:
                        if isinstance(k, ast.Constant) and isinstance(k.value, str):
                            keys.append(k.value)
    return sorted(set(keys))


def all_dict_keys(tree):
    """模块内所有字典字面量的字符串键（用于识别 drift / 链字段等）。"""
    keys = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for k in node.keys:
                if isinstance(k, ast.Constant) and isinstance(k.value, str):
                    keys.append(k.value)
    return sorted(set(keys))


def mcp_surface(src):
    """MCP sense_window 显式返回的键元组。"""
    keys = []
    m = re.search(r"for k in\s*\(([^)]*)\)", src, re.S)
    if m:
        keys = re.findall(r'"([A-Za-z_][A-Za-z0-9_]*)"', m.group(1))
    # 其它 MCP 工具的返回字段（弱抽取：json.dumps 的顶层字面键）
    extra = sorted(set(re.findall(r'json\.dumps\(\{\s*"([A-Za-z_]+)"', src)))
    return sorted(set(keys)), extra


def rest_surface(src):
    """REST 端点里是否原样返回预测 dict / 写入共享状态。"""
    leaks = []
    for i, line in enumerate(src.splitlines(), 1):
        s = line.strip()
        # 只认"整行原样 return 预测字典"；return request... 之类不算
        if re.fullmatch(r"return\s+(r|rp|rc)\s*", s):
            leaks.append({"line": i, "code": s, "kind": "returns_full_predict_dict"})
        if "live_state.update(r)" in s:
            leaks.append({"line": i, "code": s, "kind": "writes_full_dict_to_shared_state"})
    return leaks


def api_contract_check():
    """校验 REST 白名单契约：PUBLIC_FIELDS 与 PredictOut 字段一致，内部字段不得入选。"""
    src = read(API)
    tree = ast.parse(src)
    public, model_fields = None, {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "PUBLIC_FIELDS":
                    if isinstance(node.value, (ast.List, ast.Tuple)):
                        public = [e.value for e in node.value.elts
                                  if isinstance(e, ast.Constant)]
        if isinstance(node, ast.ClassDef) and node.name in ("PredictOut", "StateOut"):
            model_fields[node.name] = [n.target.id for n in node.body
                                       if isinstance(n, ast.AnnAssign)
                                       and isinstance(n.target, ast.Name)]
    forbidden = ["embedding", "probs", "coherence", "fall_alarm", "fps"]
    pub = set(public or [])
    pred_fields = set(model_fields.get("PredictOut", []))
    state_fields = set(model_fields.get("StateOut", [])) or pub  # 子类继承视为一致
    checks = {
        "public_fields_found": bool(public),
        "predict_out_matches": (pub == pred_fields),
        "state_out_matches": (pub == state_fields),
        "no_internal_fields_in_public": not (pub & set(forbidden)),
        "public_fields": public,
        "predict_out_fields": model_fields.get("PredictOut", []),
        "state_out_fields": model_fields.get("StateOut", []),
    }
    checks["passed"] = all(checks[k] for k in
                           ("public_fields_found", "predict_out_matches",
                            "state_out_matches", "no_internal_fields_in_public"))
    return checks


def acquisition_fields(md):
    """从数据字典的 markdown 表格首列抽取字段名。"""
    fields = []
    for line in md.splitlines():
        if not line.strip().startswith("|"):
            continue
        cells = [c.strip().strip("`") for c in line.strip().strip("|").split("|")]
        if len(cells) < 2:
            continue
        name = cells[0]
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_\.]{1,40}", name):
            fields.append(name)
    return sorted(set(fields))


def main():
    core_src = read(CORE)
    tree = ast.parse(core_src)
    pred_keys = dict_keys_from_assign(tree)
    module_keys = all_dict_keys(tree)
    mcp_keys, mcp_extra = mcp_surface(read(MCP))
    rest_leaks = rest_surface(read(API))
    dict_fields = acquisition_fields(read(DICT_MD)) if os.path.isfile(DICT_MD) else []

    emitted_mcp = set(mcp_keys)
    emitted_rest = set(pred_keys) & {
        k for leak in rest_leaks if leak["kind"] == "returns_full_predict_dict"
        for k in pred_keys
    } if any(l["kind"] == "returns_full_predict_dict" for l in rest_leaks) else set()
    # REST 可能透出、但表 A 未单列的字段
    extras = sorted(emitted_rest - {"presence", "activity", "conf", "amp_mean", "ratio", "embedding"})

    rows, mismatches = [], []
    for label, cands in FIELD_MAP:
        hit = next((c for c in cands if c in pred_keys or c in emitted_mcp or c in module_keys), None)
        in_pred = hit in pred_keys if hit else False
        in_mcp = hit in emitted_mcp if hit else False
        in_rest = (hit in pred_keys and bool(emitted_rest)) if hit else False
        if hit is None:
            verdict = "not_present_in_code"
        elif in_mcp:
            verdict = "emitted_mcp"
        elif in_rest:
            verdict = "emitted_rest_only"
        elif in_pred:
            verdict = "produced_internally_not_exposed"
        else:
            verdict = "present_elsewhere_in_module"
        rows.append({
            "field": label, "code_key": hit, "in_predict_dict": in_pred,
            "in_mcp_return": in_mcp, "maybe_in_rest_return": in_rest,
            "verdict": verdict,
        })
        if in_rest and not in_mcp:
            mismatches.append({
                "field": label, "code_key": hit,
                "issue": "REST 端点原样返回 predict() 字典，该字段会随响应体透出；MCP 未暴露",
            })

    out = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "sources": {"seed_core": CORE, "seed_mcp": MCP, "seed_api": API, "data_dictionary": DICT_MD},
        "predict_dict_keys": pred_keys,
        "module_dict_keys_sample": module_keys[:120],
        "module_dict_key_count": len(module_keys),
        "mcp_sense_window_keys": mcp_keys,
        "mcp_other_top_level_keys": mcp_extra,
        "rest_exposure": rest_leaks,
        "rest_only_extra_fields": extras,
        "acquisition_fields_sample": dict_fields[:80],
        "acquisition_field_count": len(dict_fields),
        "matrix": rows,
        "mismatches": mismatches,
        "notes": [
            "本审计只看源码层面：MCP 工具显式返回的键 + REST 是否原样 return 预测字典。",
            "未评估模型/嵌入的可反推性；未做重识别攻击实验，故不给出任何绝对结论。",
            "verdict=emitted_rest_only 表示字段在 REST 响应中可能出现，属于实现缺口而非设计意图。",
            "rest_only_extra_fields 列出 predict() 输出但表 A 未单列的字段（如 probs、coherence）。",
        ],
    }
    cap = scan_capture_surface()
    for row in out["matrix"]:
        attrs = FIELD_ATTRS.get(row.get("code_key") or "")
        row["attributes"] = attrs or {
            "bits": None, "identity": "未单列（见 notes）",
            "pose": "—", "cloud": "—"}
    out["capture_surface"] = cap
    out["inference_assessment"] = inference_assessment(cap)
    out["red_lines"] = red_lines()
    out["summary"] = {
        "n_output_fields": len(out["matrix"]),
        "n_fields_with_embedding_risk": sum(
            1 for r in out["matrix"]
            if "128 维" in (r["attributes"].get("identity") or "")),
        "private_jpg": cap["camera_frames_jpg"]["count_private"],
        "private_jpg_in_delivery": cap["camera_frames_jpg"]["in_delivery_zip"],
        "face_jpg_in_docx": cap["camera_frames_jpg"]["in_docx"],
        "csi_csv_count": cap["csi_raw_csv"]["count"],
        "csi_csv_in_delivery": cap["csi_raw_csv"]["in_delivery_zip"],
        "notify_default_off": not cap["notify_config_exists"],
        "attack_experiments_run": False,
    }
    # 红线自检：只看结论性字段，不看"禁用词清单"本身
    conclusion_blob = json.dumps(
        {"surface": out["matrix"], "inference": out["inference_assessment"]},
        ensure_ascii=False)
    out["red_line_selfcheck"] = {
        "banned_absent": all(b not in conclusion_blob for b in REDLINE_BANNED),
        "required_present": REDLINE_PHRASE in conclusion_blob,
    }
    out["red_line_selfcheck"]["passed"] = (
        out["red_line_selfcheck"]["banned_absent"]
        and out["red_line_selfcheck"]["required_present"])
    out["api_contract"] = api_contract_check()
    out["table_check"] = check_table()

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"written: {OUT}")
    print(f"predict keys ({len(pred_keys)}): {pred_keys}")
    print(f"MCP keys ({len(mcp_keys)}): {mcp_keys}")
    print(f"REST exposure points: {len(rest_leaks)}")
    for r in rows:
        print(f"  {r['verdict']:<32} {r['field']}  <- {r['code_key']}")
    print(f"mismatches: {len(mismatches)}")
    for m in mismatches:
        print("  !!", m["field"], m["code_key"], m["issue"])
    print(f"capture: CSI csv={out['summary']['csi_csv_count']} "
          f"(in delivery={out['summary']['csi_csv_in_delivery']}), "
          f"face jpg={out['summary']['private_jpg']} "
          f"(in delivery={out['summary']['private_jpg_in_delivery']}, "
          f"in docx={out['summary']['face_jpg_in_docx']})")
    print(f"red_line_selfcheck: {out['red_line_selfcheck']}")
    print(f"table_check: {out['table_check']}")
    return 0 if (out["red_line_selfcheck"]["passed"]
                 and out["table_check"]["passed"]) else 1


def check_mode():
    if not os.path.exists(OUT):
        print("FAIL: privacy_audit.json 不存在")
        return 1
    a = json.load(open(OUT, encoding="utf-8"))
    checks = {
        "json_present": True,
        "has_output_surface": len(a.get("matrix", [])) >= 8,
        "has_field_attributes": all("attributes" in r for r in a.get("matrix", [])),
        "has_capture_surface": "capture_surface" in a,
        "has_inference_assessment": "inference_assessment" in a,
        "red_line_passed": a.get("red_line_selfcheck", {}).get("passed", False),
        "table_passed": a.get("table_check", {}).get("passed", False),
    }
    for k, v in checks.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    raise SystemExit(check_mode() if a.check else main())
