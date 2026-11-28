# -*- coding: utf-8 -*-
r"""
WiFi 感知的几何计算 —— Fresnel 区（决定"人站哪才有效果"）

原理:
    TX 和 RX 之间不是一条"线"，而是一个橄榄形的"管"（第一 Fresnel 区）。
    只有落在管里的人，才会明显影响信号。

    第一 Fresnel 区半径（在链路中点）：
        r = 0.5 × sqrt(λ × d)      λ = 光速/频率
        2.4 GHz 时 λ ≈ 0.125 m

用法:
    python fresnel.py                # 打印 1~8 米的对照表
    python fresnel.py --d 2.5        # 查某个具体距离
"""
import argparse
import math
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

C = 3e8
FREQS = {"2.4 GHz（信道 6）": 2.437e9, "5 GHz（信道 36）": 5.18e9}


def radius(d, freq):
    lam = C / freq
    return 0.5 * math.sqrt(lam * d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=float, default=None, help="板间距（米）")
    args = ap.parse_args()

    print("=" * 72)
    print("Fresnel 区计算 —— 人必须站在多宽的范围里，才有效果")
    print("=" * 72)

    if args.d:
        d = args.d
        for name, f in FREQS.items():
            r = radius(d, f)
            print(f"\n  板距 {d:.2f} m，{name}")
            print(f"    第一 Fresnel 区半径 : {r*100:.1f} cm")
            print(f"    人在链路上的有效范围: 离连线 {r*100:.0f} cm 以内")
            print(f"    超过 {(r*100):.0f} cm 基本感知不到（信号占比 <50%）")
        print()
        return

    print("\n【2.4 GHz，λ = 12.5 cm】\n")
    print(f"{'板间距':>8}{'Fresnel 半径':>14}{'人必须站在':>26}{'评价':>16}")
    print("-" * 72)

    rows = [0.3, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0]
    for d in rows:
        r = radius(d, 2.437e9)
        # 人体的有效宽度约 0.4~0.5 m，判断"站得对不对"是否现实
        if r < 0.10:
            verdict = "[X] 几乎无效果"
        elif r < 0.18:
            verdict = "[!] 很难对准"
        elif r < 0.30:
            verdict = "[OK] 可用"
        elif r < 0.45:
            verdict = "[OK] 好用"
        else:
            verdict = "[OK] 很好"
        print(f"{d:>7.1f}m{r*100:>13.1f}cm"
              f"{'离连线 ≤ ' + f'{r*100:.0f}' + ' cm':>26}{verdict:>16}")

    print()
    print("=" * 72)
    print("结论")
    print("=" * 72)
    print("  · 板距 < 1 m  → Fresnel 半径 < 18 cm，人很难站准，几乎测不到")
    print("  · 板距 2~3 m  → 半径 25~31 cm，人站在连线上就能被感知（推荐）")
    print("  · 板距 5 m    → 半径 40 cm，更容易站准，但信号开始变弱")
    print()
    print("  我们之前的问题就出在这：")
    print("    板距 1 m、人站旁边 0.5 m → 离连线远超 18 cm → 在 Fresnel 区外")
    print("    → 挥手对射频完全没影响（实测 1.0 倍）")
    print()
    print("  周三采集的硬性要求：")
    print("    1) 板距 ≥ 2 m")
    print("    2) 人【身体】在连线上，离连线 ≤ 30 cm")
    print("    3) 采前必须验证：人走过时 RSSI 变化 ≥ 3 dB")
    print("=" * 72)


if __name__ == "__main__":
    main()
