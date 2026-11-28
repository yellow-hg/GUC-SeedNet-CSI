# -*- coding: utf-8 -*-
r"""
人形图示组件（tkinter Canvas）

说明:
    这是【状态示意图】—— 姿态由动作分类结果驱动，不是真实姿态重建。
    单天线单链路无法反推关节位置，画出来是为了直观看"现在是什么状态"。

用法:
    from figure import HumanFigure
    f = HumanFigure(canvas, cx=200, cy=260, scale=110)
    f.set_pose("walk")
    f.update(dt)        # 每帧调用，自动插值动画
    f.draw()
"""
import math


# 关节点：以"站立"为基准，y 轴向下为正
# 单位坐标：头顶约 -1.35，脚底约 +1.2
POSES = {
    "stand": {
        "head": (0.00, -1.30), "neck": (0.00, -0.95), "hip": (0.00, 0.05),
        "l_sh": (-0.20, -0.92), "l_el": (-0.24, -0.45), "l_hd": (-0.22, 0.05),
        "r_sh": (0.20, -0.92), "r_el": (0.24, -0.45), "r_hd": (0.22, 0.05),
        "l_hp": (-0.13, 0.05), "l_kn": (-0.15, 0.62), "l_ft": (-0.14, 1.18),
        "r_hp": (0.13, 0.05), "r_kn": (0.15, 0.62), "r_ft": (0.14, 1.18),
    },
    "walk": {   # 迈步，手脚交替
        "head": (0.00, -1.30), "neck": (0.00, -0.95), "hip": (0.00, 0.05),
        "l_sh": (-0.20, -0.92), "l_el": (-0.34, -0.50), "l_hd": (-0.42, -0.10),
        "r_sh": (0.20, -0.92), "r_el": (0.34, -0.48), "r_hd": (0.40, -0.05),
        "l_hp": (-0.13, 0.05), "l_kn": (-0.30, 0.58), "l_ft": (-0.44, 1.10),
        "r_hp": (0.13, 0.05), "r_kn": (0.28, 0.60), "r_ft": (0.40, 1.15),
    },
    "squat": {  # 蹲下：髋下沉，膝盖前弯
        "head": (0.00, -0.75), "neck": (0.00, -0.45), "hip": (0.00, 0.55),
        "l_sh": (-0.20, -0.42), "l_el": (-0.24, -0.10), "l_hd": (-0.22, 0.30),
        "r_sh": (0.20, -0.42), "r_el": (0.24, -0.10), "r_hd": (0.22, 0.30),
        "l_hp": (-0.13, 0.55), "l_kn": (-0.34, 0.90), "l_ft": (-0.20, 1.25),
        "r_hp": (0.13, 0.55), "r_kn": (0.34, 0.90), "r_ft": (0.20, 1.25),
    },
    "sit": {    # 坐：髋低，大腿前伸
        "head": (0.00, -0.70), "neck": (0.00, -0.40), "hip": (0.00, 0.60),
        "l_sh": (-0.20, -0.38), "l_el": (-0.26, -0.02), "l_hd": (-0.24, 0.35),
        "r_sh": (0.20, -0.38), "r_el": (0.26, -0.02), "r_hd": (0.24, 0.35),
        "l_hp": (-0.13, 0.60), "l_kn": (-0.30, 0.66), "l_ft": (-0.32, 1.10),
        "r_hp": (0.13, 0.60), "r_kn": (0.30, 0.66), "r_ft": (0.32, 1.10),
    },
    "wave": {   # 挥手：右手抬到头侧
        "head": (0.00, -1.30), "neck": (0.00, -0.95), "hip": (0.00, 0.05),
        "l_sh": (-0.20, -0.92), "l_el": (-0.24, -0.45), "l_hd": (-0.22, 0.05),
        "r_sh": (0.20, -0.92), "r_el": (0.46, -1.10), "r_hd": (0.52, -1.55),
        "l_hp": (-0.13, 0.05), "l_kn": (-0.15, 0.62), "l_ft": (-0.14, 1.18),
        "r_hp": (0.13, 0.05), "r_kn": (0.15, 0.62), "r_ft": (0.14, 1.18),
    },
    "fall": {   # 跌倒：整体躺倒（用旋转实现，这里保留站立形状）
        "head": (0.00, -1.30), "neck": (0.00, -0.95), "hip": (0.00, 0.05),
        "l_sh": (-0.20, -0.92), "l_el": (-0.34, -0.62), "l_hd": (-0.46, -0.55),
        "r_sh": (0.20, -0.92), "r_el": (0.34, -0.60), "r_hd": (0.44, -0.55),
        "l_hp": (-0.13, 0.05), "l_kn": (-0.16, 0.62), "l_ft": (-0.20, 1.18),
        "r_hp": (0.13, 0.05), "r_kn": (0.16, 0.62), "r_ft": (0.20, 1.18),
    },
    "absent": {  # 无人：与站立一样，但整体透明
        "head": (0.00, -1.30), "neck": (0.00, -0.95), "hip": (0.00, 0.05),
        "l_sh": (-0.20, -0.92), "l_el": (-0.24, -0.45), "l_hd": (-0.22, 0.05),
        "r_sh": (0.20, -0.92), "r_el": (0.24, -0.45), "r_hd": (0.22, 0.05),
        "l_hp": (-0.13, 0.05), "l_kn": (-0.15, 0.62), "l_ft": (-0.14, 1.18),
        "r_hp": (0.13, 0.05), "r_kn": (0.15, 0.62), "r_ft": (0.14, 1.18),
    },
}

# 旋转角度（度）：fall 躺倒
ROT = {"fall": 78}

LINKS = [
    ("neck", "hip"),
    ("neck", "l_sh"), ("l_sh", "l_el"), ("l_el", "l_hd"),
    ("neck", "r_sh"), ("r_sh", "r_el"), ("r_el", "r_hd"),
    ("hip", "l_hp"), ("l_hp", "l_kn"), ("l_kn", "l_ft"),
    ("hip", "r_hp"), ("r_hp", "r_kn"), ("r_kn", "r_ft"),
]

CN2POSE = {
    "走动": "walk", "行走": "walk", "跑步": "walk", "跑": "walk",
    "蹲下": "squat", "快速坐下": "sit", "坐着": "sit", "坐": "sit",
    "挥手": "wave", "站立": "stand", "转身": "stand",
    "跌倒": "fall",
    "无人": "absent", "—": "absent", "未加载模型": "stand",
}


class HumanFigure:
    """在 tkinter Canvas 上画一个会动的人形"""

    def __init__(self, canvas, cx, cy, scale=110, color="#3498DB",
                 dim_color="#2C3E50"):
        self.cv = canvas
        self.cx = cx
        self.cy = cy
        self.scale = scale
        self.color = color
        self.dim_color = dim_color

        self.pose = "stand"
        self.cur = {k: v for k, v in POSES["stand"].items()}
        self.target = dict(self.cur)
        self.rot = 0.0
        self.rot_target = 0.0
        self.alpha = 1.0
        self.alpha_target = 1.0
        self.phase = 0.0
        self.energy = 0.0

        self.items = {}
        self._build()

    def _build(self):
        self.cv.delete("fig")
        # 线条
        for i, (a, b) in enumerate(LINKS):
            w = 7 if (a == "neck" and b == "hip") else 5
            it = self.cv.create_line(0, 0, 0, 0, fill=self.color,
                                     width=w, capstyle="round",
                                     tags=("fig",))
            self.items[f"l{i}"] = (it, a, b)
        # 头
        self.items["head"] = (
            self.cv.create_oval(0, 0, 0, 0, fill=self.color,
                                outline="", tags=("fig",)), "head", None)
        # 关节点
        for j in ["l_sh", "r_sh", "l_el", "r_el", "hip",
                  "l_kn", "r_kn", "l_ft", "r_ft"]:
            it = self.cv.create_oval(0, 0, 0, 0, fill=self.dim_color,
                                     outline="", tags=("fig",))
            self.items[f"j_{j}"] = (it, j, None)

    def set_pose(self, name):
        p = CN2POSE.get(name, name)
        if p not in POSES:
            p = "stand"
        self.pose = p
        self.target = dict(POSES[p])
        self.rot_target = ROT.get(p, 0.0)
        self.alpha_target = 0.15 if p == "absent" else 1.0

    def set_energy(self, e, present=True):
        """e: 活动强度，用来让人形抖动"""
        self.energy = max(0.0, min(3.0, e))
        if present is False:
            self.alpha_target = 0.15

    def update(self, dt):
        # 姿态插值
        k = min(1.0, dt * 6.0)
        for j in self.cur:
            tx, ty = self.target[j]
            cx, cy = self.cur[j]
            self.cur[j] = (cx + (tx - cx) * k, cy + (ty - cy) * k)
        self.rot += (self.rot_target - self.rot) * k
        self.alpha += (self.alpha_target - self.alpha) * k
        self.phase += dt * (2.0 + self.energy * 2.5)

    def draw(self):
        import math as _m
        rad = _m.radians(self.rot)
        cr, sr = _m.cos(rad), _m.sin(rad)
        # 抖动幅度
        jit = min(0.10, self.energy * 0.035)
        ph = self.phase

        def tx(p):
            x, y = p
            x += _m.sin(ph) * jit
            y += _m.cos(ph * 1.7) * jit * 0.6
            xr = x * cr - y * sr
            yr = x * sr + y * cr
            return (self.cx + xr * self.scale,
                    self.cy + yr * self.scale)

        pts = {k: tx(v) for k, v in self.cur.items()}

        col = self._blend(self.color, self.alpha)

        for key, (it, a, b) in self.items.items():
            if key == "head":
                x, y = pts["head"]
                r = self.scale * 0.17
                self.cv.coords(it, x - r, y - r, x + r, y + r)
                self.cv.itemconfig(it, fill=self._blend(self.color, self.alpha))
            elif key.startswith("j_"):
                x, y = pts[a]
                r = 3.5
                self.cv.coords(it, x - r, y - r, x + r, y + r)
                self.cv.itemconfig(it, fill=self._blend("#1ABC9C", self.alpha))
            else:
                x1, y1 = pts[a]
                x2, y2 = pts[b]
                self.cv.coords(it, x1, y1, x2, y2)
                self.cv.itemconfig(it, fill=col)

    def _blend(self, hexcolor, a):
        """按 alpha 把颜色往背景色靠"""
        bg = "#1A2332"
        try:
            r1, g1, b1 = int(hexcolor[1:3], 16), int(hexcolor[3:5], 16), int(hexcolor[5:7], 16)
            r2, g2, b2 = int(bg[1:3], 16), int(bg[3:5], 16), int(bg[5:7], 16)
        except Exception:
            return hexcolor
        a = max(0.0, min(1.0, a))
        r = int(r2 + (r1 - r2) * a)
        g = int(g2 + (g1 - g2) * a)
        b = int(b2 + (b1 - b2) * a)
        return f"#{r:02x}{g:02x}{b:02x}"
