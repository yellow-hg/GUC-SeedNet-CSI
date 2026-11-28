#!/usr/bin/env bash
# 守望 · 一键安装（Linux / 树莓派 64 位）
# 用法：
#   bash install.sh            # 安装依赖 + 检查模型 + 自检
#   bash install.sh --check    # 只检查，不改动
# 可选环境变量：VENV=路径  MODEL_DIR=路径  SKIP_DEPS=1  SKIP_SELFTEST=1
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WATCH="$ROOT/watchman_seed"
RAW="${MODEL_DIR:-$ROOT/csi_firmware/tools/raw}"
CHECK=0
for a in "$@"; do
  case "$a" in
    --check) CHECK=1 ;;
    --skip-deps) SKIP_DEPS=1 ;;
    --skip-selftest) SKIP_SELFTEST=1 ;;
    *) echo "未知参数: $a"; exit 2 ;;
  esac
done

say()  { printf '%s\n' "$*"; }
step() { printf '\n== %s\n' "$*"; }
ok()   { printf '  [OK] %s\n' "$*"; }
warn() { printf '  [!] %s\n' "$*"; }
fail() { printf '  [X] %s\n' "$*"; exit "${2:-1}"; }

say "=============================================="
say "  守望 Watchman · 一键安装（Linux / 树莓派）"
say "  项目目录：$ROOT"
say "=============================================="

step "1/5 Python 与虚拟环境"
VPY=""
if [ -n "${VENV:-}" ]; then
  VPY="$VENV/bin/python"
  [ -x "$VPY" ] || fail "VENV 里没有 python：$VPY" 2
elif [ -x "$ROOT/.venv/bin/python" ]; then
  VPY="$ROOT/.venv/bin/python"
elif [ -x "$ROOT/.venv-gpu/bin/python" ]; then
  VPY="$ROOT/.venv-gpu/bin/python"
fi
if [ -z "$VPY" ]; then
  command -v python3 >/dev/null 2>&1 || fail "没有 python3。请先安装：sudo apt install -y python3 python3-venv python3-pip" 2
  [ "$CHECK" -eq 1 ] && fail "没有现成虚拟环境；正式安装会创建 $ROOT/.venv（去掉 --check）" 2
  say "  正在创建虚拟环境 $ROOT/.venv …"
  python3 -m venv "$ROOT/.venv" || fail "创建虚拟环境失败：请安装 python3-venv（sudo apt install -y python3-venv）" 3
  VPY="$ROOT/.venv/bin/python"
fi
"$VPY" -c 'import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)' \
  || fail "Python 版本过低（需要 3.10+）" 2
ok "Python $("$VPY" -c 'import sys;print(sys.version.split()[0])')  @ $VPY"

step "2/5 Python 依赖"
ARCH="$(uname -m)"
if [ "${SKIP_DEPS:-0}" = "1" ]; then
  warn "已跳过依赖安装（--skip-deps）"
else
  if "$VPY" -c 'import numpy, onnxruntime' 2>/dev/null; then
    ok "核心依赖已就绪（numpy / onnxruntime）"
  else
    REQ="$ROOT/requirements-train.txt"
    if [ "$ARCH" = "aarch64" ] || [ "$ARCH" = "arm64" ]; then
      REQ="$WATCH/requirements_pi.txt"
      say "  检测到 ARM64（树莓派），使用 $REQ"
    fi
    [ -f "$REQ" ] || fail "找不到依赖清单：$REQ" 4
    if [ "$CHECK" -eq 1 ]; then
      warn "缺少依赖；正式安装会执行：$VPY -m pip install -r $REQ"
    else
      "$VPY" -m pip install -r "$REQ" || fail "依赖安装失败。请检查网络，或换镜像：$VPY -m pip install -r $REQ -i https://mirrors.aliyun.com/pypi/simple/" 4
    fi
  fi
fi

step "3/5 模型文件"
if [ -f "$RAW/seednet_final.pth" ] || [ -f "$RAW/seednet_onsite.pth" ]; then
  ok "已找到模型（$RAW）"
else
  PKG="$ROOT/交付包v1.1/csi_firmware/tools/raw"
  if [ -d "$PKG" ] && [ "$CHECK" -eq 0 ]; then
    mkdir -p "$RAW" && cp -f "$PKG"/seednet_final.pth "$PKG"/super2n_final.pth "$PKG"/cnn_v3.pth "$RAW"/ 2>/dev/null || true
  fi
  [ -f "$RAW/seednet_final.pth" ] || fail "缺少模型。请把 seednet_final.pth 放到：$RAW（可从交付包 v1.1 复制）" 5
  ok "模型已就位"
fi

step "4/5 平台自检"
if [ "${SKIP_SELFTEST:-0}" = "1" ]; then
  warn "已跳过自检（--skip-selftest）"
else
  [ -f "$WATCH/selftest.py" ] || fail "找不到 $WATCH/selftest.py" 6
  ( cd "$WATCH" && "$VPY" selftest.py )
  [ $? -eq 0 ] || fail "自检没通过。排错：检查模型路径 / 内存（树莓派建议 2 GB 以上）/ 是否有 GPU（没有会自动用 CPU）" 6
  ok "自检通过"
fi

step "5/5 下一步"
say ""
say "  安装完成。启动："
say "    cd $WATCH && $VPY -m uvicorn seed_api:app --host 127.0.0.1 --port 8321"
say "  树莓派如果只做推理：bash watchman_seed/pi_infer.py --help 查看串口接法"
say "  浏览器打开：http://127.0.0.1:8321/"
say ""
[ "$CHECK" -eq 1 ] && say "  （--check 模式：未做任何改动）"
exit 0
