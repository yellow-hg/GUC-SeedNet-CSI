#!/usr/bin/env bash
# =============================================================================
# 守望 · Pi 5 一键安装入口（发行包 watchman-pi5-v3.0）
#
# 用法（在解压后的发行包根目录）：
#   sudo bash install.sh                      # 推荐：自动选后端（有 torch 三模型，否则 onnx）
#   sudo bash install.sh --no-torch           # 不装 torch（快、省内存，仅 onnx）
#   sudo bash install.sh --serial-port /dev/ttyACM0
#   sudo bash install.sh --app-dir /opt/watchman
#   bash install.sh --check-only              # 只检查包/环境，不改系统（非 root 可跑）
#
# 幂等：重复运行会复用已装 venv/模型/服务，只更新代码并重启。
# 失败时打印“可执行的下一步”，不抛原始堆栈。
# =============================================================================
set -u

PKG_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="${APP_DIR:-/opt/watchman}"
SERIAL_PORT="${SERIAL_PORT:-}"
WITH_TORCH=1
CHECK_ONLY=0
PASSTHRU=()

log()  { echo "[watchman-install] $*"; }
warn() { echo "[watchman-install][warn] $*" >&2; }
die()  {
  local msg="$1"; local code="${2:-1}"
  echo "" >&2
  echo "[watchman-install][error] $msg" >&2
  echo "" >&2
  echo "下一步（按顺序尝试）：" >&2
  echo "  1) 看日志：sudo journalctl -u watchman-serial -n 80 --no-pager" >&2
  echo "  2) 网络问题：ping -c1 deb.debian.org；不行就换手机热点后重跑本脚本" >&2
  echo "  3) 依赖装不上：sudo bash install.sh --no-torch（只装 onnx，体积小）" >&2
  echo "  4) 模型损坏：在电脑上重新拷贝发行包（MANIFEST.sha256 会校验）" >&2
  echo "  5) 仍失败：把本屏输出和 \`journalctl -u watchman-api -n 50\` 发给技术支持" >&2
  exit "$code"
}

while [ $# -gt 0 ]; do
  case "$1" in
    --app-dir)     APP_DIR="${2:?--app-dir 需要路径}"; shift 2 ;;
    --serial-port) SERIAL_PORT="${2:?--serial-port 需要设备路径}"; shift 2 ;;
    --no-torch)    WITH_TORCH=0; shift ;;
    --with-torch)  WITH_TORCH=1; shift ;;
    --check-only)  CHECK_ONLY=1; shift ;;
    -h|--help)     sed -n '2,18p' "$0"; exit 0 ;;
    *)             echo "[watchman-install][error] 未知参数：$1（用 --help 查看）" >&2; exit 9 ;;
  esac
done

log "发行包目录: $PKG_ROOT"
log "安装目录  : $APP_DIR"
[ -n "$SERIAL_PORT" ] && log "串口      : $SERIAL_PORT"

# ---------- 1. 包完整性 ----------
REQUIRED=(
  "VERSION"
  "MANIFEST.sha256"
  "deploy/raspi/install_pi5.sh"
  "deploy/raspi/infer_backend.py"
  "deploy/raspi/calibrate_on_pi.py"
  "deploy/raspi/bench.py"
  "deploy/raspi/watchman-serial.service"
  "deploy/raspi/watchman-app.service"
  "deploy/raspi/watchman-api.service"
  "deploy/raspi/watchman-watchdog.service"
  "deploy/raspi/watchdog.sh"
  "watchman_seed/seed_api.py"
  "watchman_seed/seed_core.py"
  "csi_firmware/tools/serial_live.py"
  "models/seednet_final.pth"
  "models/unified_model.pth"
  "models/onsite_head_super.npz"
  "models/onsite_head_P03.npz"
  "models/seednet_final.onnx"
  "models/seednet_final.onnx.data"
)
missing=0
for f in "${REQUIRED[@]}"; do
  if [ ! -e "$PKG_ROOT/$f" ]; then warn "缺少: $f"; missing=$((missing + 1)); fi
done
[ "$missing" -eq 0 ] || die "发行包缺少 $missing 个必需文件：请重新解压/拷贝（不要只拷一半）" 2

VERSION="$(cat "$PKG_ROOT/VERSION" 2>/dev/null || echo unknown)"
log "发行版本: $VERSION"

if command -v sha256sum >/dev/null 2>&1; then
  if ! ( cd "$PKG_ROOT" && sha256sum -c MANIFEST.sha256 >/tmp/watchman_manifest.log 2>&1 ); then
    warn "MANIFEST 校验失败：$(tail -n 3 /tmp/watchman_manifest.log 2>/dev/null)"
    die "发行包文件损坏（U 盘拷贝不完整）。请在电脑上重新拷贝整个目录，或重新解压 tar.gz。" 3
  fi
  log "MANIFEST.sha256 校验通过"
else
  warn "系统没有 sha256sum，跳过完整性校验（仍可安装）"
fi

# ---------- 2. 环境检查 ----------
if [ "$CHECK_ONLY" -eq 0 ] && [ "$(id -u)" -ne 0 ]; then
  die "需要 root 权限：请用  sudo bash install.sh  重新执行" 4
fi

PI5=0
if [ -r /proc/device-tree/model ]; then
  MODEL="$(tr -d '\0' < /proc/device-tree/model)"
  case "$MODEL" in *"Raspberry Pi 5"*) PI5=1 ;; esac
  log "设备型号: $MODEL"
else
  MODEL="unknown"
fi
if [ "$PI5" -eq 0 ]; then
  if [ "$CHECK_ONLY" -eq 1 ]; then
    warn "不是 Raspberry Pi 5（model=$MODEL）；正式安装会拒绝，以免装错机器"
  else
    die "本发行包只支持 Raspberry Pi 5（当前 model=$MODEL）。Pi 4 请用旧版 onnx 包，或换 Pi 5。" 5
  fi
fi

if [ "$CHECK_ONLY" -eq 0 ]; then
  FREE_KB="$(df -Pk "$(dirname "$APP_DIR")" 2>/dev/null | awk 'NR==2 {print $4}')"
  [ -n "$FREE_KB" ] || FREE_KB=0
  FREE_MB=$((FREE_KB / 1024))
  log "可用磁盘: ${FREE_MB} MB"
  if [ "$FREE_MB" -lt 2048 ]; then
    die "磁盘空间不足（需要 ≥2 GB 空闲，当前 ${FREE_MB} MB）。请清理 SD 卡或换更大容量的卡。" 6
  fi
fi

# ---------- 3. 准备安装源（models → tools/raw）----------
# install_pi5.sh 期望仓库布局；发行包把权重放在 models/，这里做一次幂等映射。
RAW_DIR="$PKG_ROOT/csi_firmware/tools/raw"
if [ "$CHECK_ONLY" -eq 0 ]; then
  mkdir -p "$RAW_DIR"
  for f in "$PKG_ROOT"/models/*; do
    [ -e "$f" ] || continue
    base="$(basename "$f")"
    if [ ! -e "$RAW_DIR/$base" ] || [ "$(stat -c%s "$f")" != "$(stat -c%s "$RAW_DIR/$base" 2>/dev/null || echo 0)" ]; then
      cp -f "$f" "$RAW_DIR/$base" || die "复制模型失败：$f（磁盘满/只读？）" 7
    fi
  done
  log "模型已就绪（$(ls -1 "$RAW_DIR" | wc -l) 个文件）"
fi

# ---------- 4. 调用 Pi5 安装器 ----------
if [ "$CHECK_ONLY" -eq 1 ]; then
  log "包检查通过（--check-only）；未修改系统。"
  log "正式安装：sudo bash install.sh $([ "$WITH_TORCH" -eq 0 ] && echo '--no-torch')"
  exit 0
fi

INSTALL_ARGS=(--app-dir "$APP_DIR")
[ -n "$SERIAL_PORT" ] && INSTALL_ARGS+=(--serial-port "$SERIAL_PORT")
[ "$WITH_TORCH" -eq 0 ] && INSTALL_ARGS+=(--no-torch)

# 幂等：已有 venv 且依赖齐全 → --skip-venv（不重复下载/编译）
VENV_PY="$APP_DIR/venv/bin/python"
if [ -x "$VENV_PY" ]; then
  if "$VENV_PY" -c "import fastapi, uvicorn, onnxruntime" >/dev/null 2>&1; then
    if [ "$WITH_TORCH" -eq 0 ] || "$VENV_PY" -c "import torch" >/dev/null 2>&1; then
      log "检测到已安装的 venv，本次跳过依赖安装（增量更新代码/服务）"
      INSTALL_ARGS+=(--skip-venv)
    fi
  fi
fi

log "开始安装（首次约 5-15 分钟，取决于网络与 torch 下载）…"
INSTALL_LOG="${TMPDIR:-/tmp}/watchman-install.log"
( cd "$PKG_ROOT" && bash deploy/raspi/install_pi5.sh "${INSTALL_ARGS[@]}" ) 2>&1 | tee "$INSTALL_LOG"
rc=${PIPESTATUS[0]}
if [ "$rc" -ne 0 ]; then
  echo "" >&2
  echo "===== 真实失败原因（安装器最后 25 行）=====" >&2
  tail -25 "$INSTALL_LOG" >&2
  echo "==========================================" >&2
  die "安装器返回失败（exit=$rc）。上面就是原因；完整日志：$INSTALL_LOG" "$rc"
fi

# ---------- 5. 结束信息 ----------
HOST="$(hostname 2>/dev/null || echo watchman)"
IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
echo ""
echo "============================================================"
echo " 守望 · Pi 5 安装完成（$VERSION）"
echo "------------------------------------------------------------"
echo " 看板：      http://${HOST}.local:8321/"
echo " PWA/APP：   http://${HOST}.local:8080/"
echo " API 健康：  http://${HOST}.local:8321/health"
[ -n "$IP" ] && echo " 本机 IP：   $IP（浏览器也可用 http://$IP:8321/）"
echo ""
echo " 账号提示：用户名/密码 = 你烧录时在 Raspberry Pi Imager 里设置的那个；"
echo "           本系统没有默认账号。SSH 登录：ssh <你的用户名>@${HOST}.local"
echo ""
echo " 性能基准：  cd $APP_DIR/csi_firmware/tools && $APP_DIR/venv/bin/python bench.py --backend both --windows 30"
echo " 现场校准：  $APP_DIR/venv/bin/python $APP_DIR/csi_firmware/tools/calibrate_on_pi.py --port ${SERIAL_PORT:-/dev/ttyUSB0} --room 主卧"
echo " 日志：      journalctl -u watchman-serial -f"
echo " 重启服务：  sudo systemctl restart watchman-api watchman-serial watchman-app"
echo "============================================================"
exit 0
