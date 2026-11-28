@echo off
cd /d F:\newwork\csi_firmware\tools
set PYTHONUNBUFFERED=1

echo ============ 实验1: 基线 v2 (仅P1) 40轮 ============
python train_unified.py --mode v2 --no-dann --epochs 40 --bs 64

echo.
echo ============ 实验2: v1 联合训练 (无DANN) 25轮 ============
python train_unified.py --mode v1 --no-dann --epochs 25 --bs 64

echo.
echo ============ 实验3: v1 联合训练 + DANN 25轮 ============
python train_unified.py --mode v1 --dann --epochs 25 --bs 64

echo.
echo ============ 实验4: v3 全数据(含P2) + DANN 25轮 ============
python train_unified.py --mode v3 --dann --epochs 25 --bs 64

echo.
echo ALL DONE
