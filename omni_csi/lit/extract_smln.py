# -*- coding: utf-8 -*-
"""Extract main text/tables from downloaded Hindawi article HTML."""
import re
import sys
import lxml.html as LH

SRC = r"F:\newwork\omni_csi\lit\smln.html"
OUT = r"F:\newwork\omni_csi\lit\smln.txt"

html = open(SRC, encoding="utf-8", errors="ignore").read()
doc = LH.fromstring(html)

# 去掉导航/脚本/样式
for bad in doc.xpath("//script|//style|//nav|//footer|//header"):
    bad.getparent().remove(bad)

# 主文章容器：优先找包含 h1 标题的 article
article = None
for cand in doc.xpath("//article"):
    if "Multitask Learning" in cand.text_content():
        article = cand
        break
if article is None:
    article = doc.body

lines = []
for el in article.iter():
    tag = el.tag.lower() if isinstance(el.tag, str) else ""
    if tag in ("h1", "h2", "h3", "h4"):
        t = " ".join(el.text_content().split())
        if t:
            lines.append("\n" + "#" * int(tag[1]) + " " + t)
    elif tag == "p":
        t = " ".join(el.text_content().split())
        if t and len(t) > 20:
            lines.append(t)
    elif tag == "table":
        rows = []
        for tr in el.xpath(".//tr"):
            cells = [" ".join(td.text_content().split()) for td in tr.xpath("./th|./td")]
            if any(cells):
                rows.append(" | ".join(cells))
        if rows:
            lines.append("\n[TABLE]\n" + "\n".join(rows) + "\n[/TABLE]\n")

text = "\n".join(lines)
open(OUT, "w", encoding="utf-8").write(text)
print("chars", len(text), "->", OUT)
print(text[:2000])
