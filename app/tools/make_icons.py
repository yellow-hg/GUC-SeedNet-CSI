#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 PWA 图标 PNG（设计源：icons/icon.svg，几何参数与 SVG 一致）。

环境没有 SVG 光栅化器（cairosvg/inkscape/magick 均不可用），
因此这里用 Pillow 按同一套几何参数绘制，并保持与 icon.svg 视觉一致。
"""
from PIL import Image, ImageDraw

SS = 4  # 超采样倍数
SIZE = 512


def lerp(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def draw_icon(size=512, maskable=False):
    w = size * SS
    img = Image.new("RGBA", (w, w), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    s = w / SIZE

    # 背景：圆角矩形 + 对角渐变（maskable 用满幅，保证安全区外也有底色）
    c0, c1 = (11, 18, 32), (16, 29, 56)
    radius = 0 if maskable else int(112 * s)
    if radius:
        # 先画渐变底，再用圆角蒙版裁切
        bg = Image.new("RGBA", (w, w), (0, 0, 0, 0))
        bd = ImageDraw.Draw(bg)
        for y in range(w):
            t = (y / max(1, w - 1)) * 0.6
            bd.line([(0, y), (w, y)], fill=lerp(c0, c1, t) + (255,))
        mask = Image.new("L", (w, w), 0)
        ImageDraw.Draw(mask).rounded_rectangle([0, 0, w - 1, w - 1], radius=radius, fill=255)
        bg.putalpha(mask)
        img.alpha_composite(bg)
        d = ImageDraw.Draw(img)
    else:
        for y in range(w):
            t = (y / max(1, w - 1)) * 0.6
            d.line([(0, y), (w, y)], fill=lerp(c0, c1, t) + (255,))

    # maskable：整体内容缩到 80%，留出安全区
    k = 0.80 if maskable else 1.0
    cx, cy = w / 2, w / 2

    def P(x, y):
        """把 SVG 坐标（512 基准）映射到当前画布，支持 maskable 缩放。"""
        return (cx + (x - 256) * s * k, cy + (y - 256) * s * k)

    blue = (56, 189, 248)
    waves = [(318, 212, 40), (318, 212, 92), (318, 212, 144)]
    for i, (x, y, r) in enumerate(waves):
        box = [P(x - r, y - r), P(x + r, y + r)]
        box = [box[0][0], box[0][1], box[1][0], box[1][1]]
        col = blue + (255 if i != 1 else 191,)
        d.arc(box, start=-62, end=62, fill=col, width=max(1, int(22 * s * k)))

    # 人形：头 + 肩部圆顶
    hx, hy, hr = 176, 214, 46
    d.ellipse([P(hx - hr, hy - hr)[0], P(hx - hr, hy - hr)[1],
               P(hx + hr, hy + hr)[0], P(hx + hr, hy + hr)[1]], fill=(232, 238, 252, 255))
    body = [P(108, 288), P(244, 496)]
    d.pieslice([body[0][0], body[0][1], body[1][0], body[1][1]], start=180, end=360,
               fill=(232, 238, 252, 255))

    # 状态点
    gx, gy, gr = 374, 374, 30
    d.ellipse([P(gx - gr - 5, gy - gr - 5)[0], P(gx - gr - 5, gy - gr - 5)[1],
               P(gx + gr + 5, gy + gr + 5)[0], P(gx + gr + 5, gy + gr + 5)[1]],
              fill=(11, 18, 32, 255))
    d.ellipse([P(gx - gr, gy - gr)[0], P(gx - gr, gy - gr)[1],
               P(gx + gr, gy + gr)[0], P(gx + gr, gy + gr)[1]], fill=(34, 197, 94, 255))

    return img.resize((size, size), Image.LANCZOS)


def main():
    import os
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "icons")
    out = os.path.normpath(out)
    os.makedirs(out, exist_ok=True)
    jobs = [
        ("icon-192.png", 192, False),
        ("icon-512.png", 512, False),
        ("icon-maskable-512.png", 512, True),
        ("apple-touch-icon-180.png", 180, True),
        ("favicon-32.png", 32, False),
    ]
    for name, size, maskable in jobs:
        img = draw_icon(size, maskable=maskable)
        path = os.path.join(out, name)
        img.save(path, "PNG", optimize=True)
        print("%-28s %4dx%-4d %6d bytes" % (name, size, size, os.path.getsize(path)))


if __name__ == "__main__":
    main()
