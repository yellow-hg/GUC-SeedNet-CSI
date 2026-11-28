#!/usr/bin/env bash
# =============================================================================
# 守望 · 树莓派一键安装（Pi 4/5，ARM64 Debian Bookworm）
#
# 用法（在仓库根目录）：
#   sudo bash deploy/raspi/install_pi.sh
#   sudo bash deploy/raspi/install_pi.sh --serial-port /dev/ttyACM0
#   sudo bash deploy/raspi/install_pi.sh --app-dir /opt/watchman --no-uart
#   bash deploy/raspi/install_pi.sh --check-only     # 只检查文件/环境，不改系统
#
# 参数：
#   --app-dir DIR       安装目录（默认 /opt/watchman）
#   --serial-port DEV   串口设备（默认自动探测 /dev/ttyUSB0、/dev/ttyACM0）
#   --no-apt            跳过 apt 安装（离线/已装好依赖时）
#   --no-uart           跳过 raspi-config 串口设置
#   --skip-venv         跳过 venv 创建与 pip 安装（仅更新代码/服务）
#   --no-start          只安装、不启动服务
#   --check-only        只做静态检查并打印计划（非 root 也可运行）
# =============================================================================
set -euo pipefail

APP_DIR="${APP_DIR:-/opt/watchman}"
SERIAL_PORT="${SERIAL_PORT:-}"
NO_APT=0
NO_UART=0
SKIP_VENV=0
NO_START=0
CHECK_ONLY=0

log()  { echo "[install] $*"; }
warn() { echo "[install][warn] $*" >&2; }
die()  { echo "[install][error] $*" >&2; exit 1; }

while [ $# -gt 0 ]; do
  case "$1" in
    --app-dir)      APP_DIR="${2:?--app-dir 需要路径}"; shift 2 ;;
    --serial-port)  SERIAL_PORT="${2:?--serial-port 需要设备路径}"; shift 2 ;;
    --no-apt)       NO_APT=1; shift ;;
    --no-uart)      NO_UART=1; shift ;;
    --skip-venv)    SKIP_VENV=1; shift ;;
    --no-start)     NO_START=1; shift ;;
    --check-only)   CHECK_ONLY=1; shift ;;
    -h|--help)      sed -n '2,22p' "$0"; exit 0 ;;
    *)              die "未知参数：$1（用 --help 查看用法）" ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
TOOLS_SRC="$SRC_DIR/csi_firmware/tools"
RAW_SRC="$TOOLS_SRC/raw"
WATCH_SRC="$SRC_DIR/watchman_seed"

log "安装目录: $APP_DIR"
log "源码目录: $SRC_DIR"

# ---------- 0. 静态检查（非 root 可跑） ----------
missing=0
for f in \
  "$WATCH_SRC/seed_api.py" \
  "$WATCH_SRC/seed_core.py" \
  "$WATCH_SRC/static/index.html" \
  "$TOOLS_SRC/serial_live.py" \
  "$TOOLS_SRC/config.py" \
  "$SCRIPT_DIR/onnx_infer.py" \
  "$SCRIPT_DIR/requirements-pi.txt" \
  "$RAW_SRC/seednet_final.onnx" \
  "$RAW_SRC/seednet_final.onnx.data" \
  "$RAW_SRC/onsite_head_super.npz" \
       "$RAW_SRC/fused9.onnx" ; do
  if [ ! -f "$f" ]; then warn "缺少文件: $f"; missing=$((missing + 1)); fi
done
if [ "$missing" -gt 0 ]; then
  die "缺少 $missing 个必需文件，请确认在完整仓库中运行（模型在 csi_firmware/tools/raw/）"
fi

ARCH="$(uname -m)"
if [ "$ARCH" != "aarch64" ] && [ "$ARCH" != "arm64" ]; then
  warn "当前架构是 $ARCH，不是 aarch64/arm64；本脚本面向树莓派 64 位系统"
  if [ "$CHECK_ONLY" -eq 0 ]; then
    warn "为安全起见停止安装；确认要装请加环境变量 FORCE_ARCH=1"
    [ "${FORCE_ARCH:-0}" = "1" ] || exit 2
  fi
fi

if [ -z "$SERIAL_PORT" ]; then
  for p in /dev/ttyUSB0 /dev/ttyACM0; do
    if [ -e "$p" ]; then SERIAL_PORT="$p"; break; fi
  done
fi
[ -n "$SERIAL_PORT" ] || SERIAL_PORT="/dev/ttyUSB0"
log "串口设备: $SERIAL_PORT（未插板时为默认值；插上后重跑本脚本可自动识别）"

if [ "$CHECK_ONLY" -eq 1 ]; then
  log "静态检查通过（--check-only）；未修改系统。"
  log "计划：复制代码到 $APP_DIR，建 venv，安装依赖，注册 3 个 systemd 服务"
  exit 0
fi

[ "$(id -u)" -eq 0 ] || die "需要 root：请用 sudo bash $0"

# ---------- 1. apt 依赖 ----------
if [ "$NO_APT" -eq 0 ]; then
  log "apt 安装基础依赖（python3-venv / openblas / curl）…"
  apt-get update -qq || warn "apt-get update 失败（离线环境可加 --no-apt）"
  DEBIAN_FRONTEND=noninteractive apt-get install -y python3-venv python3-pip curl \
      libopenblas0 libopenblas-dev >/dev/null || die "apt 安装失败"
  # ATLAS 在 Bookworm 上可能已无包；失败不影响（onnxruntime 自带内核）
  DEBIAN_FRONTEND=noninteractive apt-get install -y libatlas-base-dev >/dev/null 2>&1 \
      || warn "libatlas-base-dev 不可用（可忽略）"
  # portaudio 可选（本项目不需要麦克风；保留提示）
  log "提示：需要音频时可另装 libportaudio2（本项目不依赖）"
fi

# ---------- 2. 用户与目录 ----------
if ! id -u watchman >/dev/null 2>&1; then
  log "创建系统用户 watchman"
  useradd -r -m -d /var/lib/watchman -s /usr/sbin/nologin watchman
fi
usermod -aG dialout watchman 2>/dev/null || warn "加入 dialout 组失败（串口可能无权限）"

mkdir -p "$APP_DIR/watchman_seed" "$APP_DIR/csi_firmware/tools/raw" \
         "$APP_DIR/watchman_seed/data" "$APP_DIR/logs"

# ---------- 3. 复制代码与模型 ----------
log "复制 watchman_seed（API/看板）…"
cp -a "$WATCH_SRC/." "$APP_DIR/watchman_seed/"
rm -rf "$APP_DIR/watchman_seed/data" "$APP_DIR/watchman_seed/__pycache__"
mkdir -p "$APP_DIR/watchman_seed/data"

log "复制串口推理与 ONNX 后端…"
install -m 644 "$TOOLS_SRC/config.py"      "$APP_DIR/csi_firmware/tools/config.py"
install -m 644 "$TOOLS_SRC/serial_live.py" "$APP_DIR/csi_firmware/tools/serial_live.py"
install -m 644 "$SCRIPT_DIR/onnx_infer.py"  "$APP_DIR/csi_firmware/tools/onnx_infer.py"
install -m 644 "$SCRIPT_DIR/infer_backend.py" "$APP_DIR/csi_firmware/tools/infer_backend.py"

log "复制模型（ONNX 两文件 + 现场头 + 基线 + fused9 可选）…"
install -m 644 "$RAW_SRC/seednet_final.onnx"      "$APP_DIR/csi_firmware/tools/raw/"
install -m 644 "$RAW_SRC/seednet_final.onnx.data" "$APP_DIR/csi_firmware/tools/raw/"
install -m 644 "$RAW_SRC/onsite_head_super.npz"   "$APP_DIR/csi_firmware/tools/raw/"
for opt in amp_baseline_onsite.json amp_baseline.json; do
  if [ -f "$RAW_SRC/$opt" ]; then
    install -m 644 "$RAW_SRC/$opt" "$APP_DIR/csi_firmware/tools/raw/"
  fi
done

install -m 644 "$SCRIPT_DIR/requirements-pi.txt" "$APP_DIR/requirements-pi.txt"
install -m 644 "$SCRIPT_DIR/README-pi.md"        "$APP_DIR/README-pi.md" 2>/dev/null || true
install -m 755 "$SCRIPT_DIR/watchdog.sh"         "$APP_DIR/watchdog.sh"

# ---------- 4. venv + 依赖 ----------
if [ "$SKIP_VENV" -eq 0 ]; then
  log "创建 venv 并安装依赖（首次 3-8 分钟）…"
  python3 -m venv "$APP_DIR/venv" || die "venv 创建失败：请确认已装 python3-venv"
  "$APP_DIR/venv/bin/pip" install --upgrade pip >/dev/null
  "$APP_DIR/venv/bin/pip" install -r "$APP_DIR/requirements-pi.txt" \
      || die "pip 安装失败：检查网络；离线可用 pip download 预下载 whl 后 --no-index 安装"
else
  log "跳过 venv（--skip-venv）"
fi

# ---------- 5. 环境文件 ----------
log "写入 $APP_DIR/watchman.env"
cat > "$APP_DIR/watchman.env" <<EOF
# 守望 · 运行时环境（install_pi.sh 生成）
WATCHMAN_ROOT=$APP_DIR
WATCHMAN_DATA_DIR=$APP_DIR/watchman_seed/data
WATCHMAN_STATE_FILE=$APP_DIR/watchman_seed/data/live_state.json
WATCHMAN_RAW=$APP_DIR/csi_firmware/tools/raw
WATCHMAN_SERIAL_PORT=$SERIAL_PORT
PYTHONUNBUFFERED=1
EOF

# ---------- 6. systemd 服务 ----------
log "安装 systemd 服务…"
for unit in watchman-api watchman-serial watchman-watchdog; do
  sed -e "s|@APP_DIR@|$APP_DIR|g" -e "s|@SERIAL_PORT@|$SERIAL_PORT|g" \
      "$SCRIPT_DIR/$unit.service" > "/etc/systemd/system/$unit.service"
  chmod 644 "/etc/systemd/system/$unit.service"
done
chown -R watchman:watchman "$APP_DIR"
chmod 755 "$APP_DIR/watchdog.sh"

# ---------- 7. 串口（UART） ----------
if [ "$NO_UART" -eq 0 ]; then
  if command -v raspi-config >/dev/null 2>&1; then
    log "设置串口：raspi-config nonint do_serial 1（关闭串口登录终端，启用 UART）"
    raspi-config nonint do_serial 1 || warn "raspi-config 串口设置失败（USB 转串口仍可用）"
  else
    warn "未找到 raspi-config，跳过 UART 设置（USB 转串口板不需要它）"
  fi
fi

# ---------- 8. 后端自检（不启动服务也能验证模型） ----------
if [ -x "$APP_DIR/venv/bin/python" ]; then
  log "ONNX 后端自检（无 torch 环境验证）…"
  ( cd "$APP_DIR/csi_firmware/tools" && \
    "$APP_DIR/venv/bin/python" serial_live.py --backend onnx --backend-check ) \
    || die "ONNX 自检失败：看上面报错；检查 .onnx.data 是否同目录、模型是否完整"
fi

systemctl daemon-reload

# ---------- 9. 启动 ----------
if [ "$NO_START" -eq 0 ]; then
  log "启用并启动服务…"
  systemctl enable watchman-api watchman-serial watchman-watchdog >/dev/null 2>&1 || true
  systemctl restart watchman-api
  systemctl restart watchman-serial
  systemctl restart watchman-watchdog
  ok=0
  for _ in $(seq 1 30); do
    if curl -fsS --max-time 2 http://127.0.0.1:8321/api/state >/dev/null 2>&1; then ok=1; break; fi
    sleep 1
  done
  if [ "$ok" -eq 1 ]; then
    log "API 正常：http://127.0.0.1:8321/"
  else
    warn "API 30 秒内未就绪，执行下面命令看日志：journalctl -u watchman-api -n 50 --no-pager"
  fi
else
  log "已跳过启动（--no-start）；手动：systemctl start watchman-api watchman-serial watchman-watchdog"
fi

IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
[ -n "$IP" ] || IP="<树莓派IP>"
cat <<EOF

============================================================
 守望 · 树莓派安装完成
------------------------------------------------------------
 安装目录 : $APP_DIR
 串口     : $SERIAL_PORT
 看板     : http://$IP:8321/
 日志     : journalctl -u watchman-api -f
            journalctl -u watchman-serial -f
            journalctl -u watchman-watchdog -f
 重启服务 : sudo systemctl restart watchman-api watchman-serial
 断电自启 : 已 enable（开机自动拉起，无需手工）
============================================================
EOF
