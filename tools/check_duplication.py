#!/usr/bin/env python3
"""内部查重：跨稿件重合、同稿重复、模板句统计。

显式边界：本脚本只能查"我们自己文件之间"的重合，
不能替代 iThenticate / Turnitin 对已发表文献的比对。
"""
from __future__ import annotations
import itertools, pathlib, re
from collections import Counter, defaultdict

BASE = pathlib.Path(r"F:\newwork\论文-2026")
FILES = {
    "P1-EN": BASE / "EN" / "P1_Deployment_Reality_ESP32_CSI_EN.md",
    "P2-EN": BASE / "EN" / "P2_Ensemble_Coverage_Mismatch_EN.md",
    "P1-ZH": BASE / "ZH" / "P1_低成本ESP32_CSI部署现实_中文投稿版.md",
    "P2-ZH": BASE / "ZH" / "P2_集成失效_中文投稿版.md",
    "校报":   BASE / "校报" / "吉利校报_低成本WiFi跌倒监测部署实证_中文.md",
}
BOILER = re.compile(
    r"(CRediT|AUTHOR CONTRIBUTION|CONFLICT OF INTEREST|FUNDING|DATA AVAILABILITY|"
    r"ETHICS|AI-ASSISTED|作者贡献|利益冲突|基金|数据可用性|伦理|AI 使用|REFERENCES|参考文献)",
    re.I)


def clean(t: str) -> str:
    """去掉标题、表格、图、参考文献、声明区块。"""
    t = t.split("## REFERENCES")[0].split("## 参考文献")[0]
    out, skip = [], False
    for ln in t.split("\n"):
        if ln.startswith("## ") and BOILER.search(ln):
            skip = True
            continue
        if skip and ln.startswith("## "):
            skip = False
        if not skip and not ln.lstrip().startswith(("|", "![", "**TABLE", "**表")):
            out.append(ln)
    return "\n".join(out)


def words(t: str, lang: str):
    if lang == "zh":
        return re.findall(r"[\u4e00-\u9fa5]", t)
    return [w.lower() for w in re.findall(r"[A-Za-z][A-Za-z\-']+", t)]


def shingles(tok, n):
    return set(tuple(tok[i:i + n]) for i in range(len(tok) - n + 1))


def sents(t: str, lang: str):
    if lang == "zh":
        parts = re.split(r"[。！？]", t)
    else:
        parts = re.split(r"(?<=[.!?])\s+", t)
    return [s.strip() for s in parts if len(s.strip()) > (40 if lang == "en" else 20)]


texts = {}
for k, p in FILES.items():
    lang = "zh" if k.endswith("ZH") or k == "校报" else "en"
    texts[k] = (clean(p.read_text(encoding="utf-8")), lang)

print("=" * 62)
print("内部查重报告（仅比对工作区内自建稿件）")
print("=" * 62)

# ── 1. 跨稿件 n-gram 重合 ──
print("\n[1] 跨稿件重合率（中文用 5 字 shingle，英文用 8 词 shingle）")
print(f"    {'A':<7}{'B':<7}{'A被覆盖':>10}{'B被覆盖':>10}")
pairs = [("P1-EN", "P2-EN"), ("P1-ZH", "P2-ZH"), ("P1-ZH", "校报"), ("P2-ZH", "校报"),
         ("P1-EN", "P1-ZH"), ("P2-EN", "P2-ZH")]
for a, b in pairs:
    (ta, la), (tb, lb) = texts[a], texts[b]
    if la != lb:
        print(f"    {a:<7}{b:<7}{'跨语言不适用':>20}")
        continue
    n = 5 if la == "zh" else 8
    sa, sb = shingles(words(ta, la), n), shingles(words(tb, lb), n)
    inter = len(sa & sb)
    ra = inter / max(1, len(sa)) * 100
    rb = inter / max(1, len(sb)) * 100
    flag = "  ⚠" if max(ra, rb) > 15 else "  OK"
    print(f"    {a:<7}{b:<7}{ra:>9.2f}%{rb:>9.2f}%{flag}")

# ── 2. 同稿内部重复句 ──
print("\n[2] 同稿内部重复（完全相同句）")
for k, (t, lang) in texts.items():
    ss = sents(t, lang)
    dup = [s for s, c in Counter(ss).items() if c > 1]
    print(f"    {k:<7} 句数 {len(ss):>4} | 重复 {len(dup)} 句 {'  ⚠ ' + dup[0][:60] if dup else ''}")

# ── 3. 英文模板句（声明区之外不应出现的套话） ──
print("\n[3] 英文套话/文献腔检查")
CLICHE = ["plays a crucial role", "it is worth noting", "in recent years", "has attracted",
          "extensive attention", "with the development of", "delve into", "leverage the",
          "in the realm of", "paves the way"]
t1 = texts["P1-EN"][0]
t2 = texts["P2-EN"][0]
hit = 0
for c in CLICHE:
    n1 = t1.lower().count(c); n2 = t2.lower().count(c)
    if n1 or n2:
        print(f"    ⚠ '{c}': P1={n1} P2={n2}")
        hit += 1
print(f"    {'未发现文献腔套话' if hit == 0 else f'共 {hit} 类'}")

# ── 4. 长句重合（可能整段复制） ──
print("\n[4] 跨稿件长句完全相同")
s1 = set(sents(texts["P1-EN"][0], "en"))
s2 = set(sents(texts["P2-EN"][0], "en"))
same = [s for s in s1 & s2]
print(f"    P1-EN 与 P2-EN 完全相同的长句: {len(same)} 句")
for s in same[:6]:
    print(f"      • {s[:110]}")

# ── 5. 与中文版是否逐字对应（判断是否为独立写作） ──
print("\n[5] 中英对照一致性（抽样：数字集合）")
def nums(t):
    return set(re.findall(r"\d+\.\d+", t))
for pair in (("P1-EN", "P1-ZH"), ("P2-EN", "P2-ZH")):
    a, b = nums(texts[pair[0]][0]), nums(texts[pair[1]][0])
    only_a, only_b = sorted(a - b), sorted(b - a)
    print(f"    {pair[0]} vs {pair[1]}: 共同 {len(a & b)} 个数字")
    if only_a: print(f"      仅英文有: {only_a[:8]}")
    if only_b: print(f"      仅中文有: {only_b[:8]}")

print("\n" + "=" * 62)
print("边界声明：本报告不比对任何已发表文献。投稿前仍须用")
print("iThenticate / Turnitin / CrossCheck 做一次外部查重。")
print("=" * 62)
