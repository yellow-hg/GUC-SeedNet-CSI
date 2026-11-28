# -*- coding: utf-8 -*-
"""工程结构与 C 代码括号平衡性检查（编译前的静态自检）"""
import os
import re

ROOT = r"F:\newwork\csi_firmware"

print("=" * 64)
print("工程结构")
print("=" * 64)
for dirpath, dirnames, filenames in os.walk(ROOT):
    rel = os.path.relpath(dirpath, ROOT)
    depth = 0 if rel == "." else rel.count(os.sep) + 1
    ind = "  " * depth
    print(f"{ind}{os.path.basename(dirpath)}/")
    for f in sorted(filenames):
        sz = os.path.getsize(os.path.join(dirpath, f))
        print(f"{ind}  {f}  ({sz} B)")

print()
print("=" * 64)
print("C 文件静态检查")
print("=" * 64)

files = [
    r"csi_tx\main\main.c",
    r"csi_rx\main\main.c",
]

for rel in files:
    path = os.path.join(ROOT, rel)
    src = open(path, encoding="utf-8").read()

    # 去掉注释与字符串字面量后再数括号
    s = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    s = re.sub(r"//[^\n]*", "", s)
    s = re.sub(r'"(?:\\.|[^"\\])*"', '""', s)
    s = re.sub(r"'(?:\\.|[^'\\])*'", "''", s)

    pairs = {
        "{": s.count("{"),
        "}": s.count("}"),
        "(": s.count("("),
        ")": s.count(")"),
    }
    ok = pairs["{"] == pairs["}"] and pairs["("] == pairs[")"]

    print(f"\n{rel}")
    print(f"  行数        : {src.count(chr(10)) + 1}")
    print(f"  花括号      : {{={pairs['{']}  }}={pairs['}']}")
    print(f"  圆括号      : (={pairs['(']}  )={pairs[')']}")
    print(f"  平衡        : {'OK' if ok else 'MISMATCH!'}")

    # 关键 API 检查
    checks = {
        "esp_wifi_set_csi": "esp_wifi_set_csi",
        "esp_wifi_set_csi_rx_cb": "esp_wifi_set_csi_rx_cb",
        "esp_wifi_set_csi_config": "esp_wifi_set_csi_config",
    }
    for label, needle in checks.items():
        mark = "有" if needle in src else "—"
        print(f"  {label:<28}: {mark}")

    # 头文件
    incs = re.findall(r'#include\s+"([^"]+)"', src)
    print(f"  本地头文件  : {', '.join(incs) if incs else '(无)'}")

print()
print("=" * 64)
print("检查完成")
print("=" * 64)
