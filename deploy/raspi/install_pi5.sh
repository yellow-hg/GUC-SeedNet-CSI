#!/usr/bin/env bash
# =============================================================================
# 守望 · 树莓派 5 一键安装（Pi 5 / 16GB，ARM64 Debian Bookworm）
#
# 用法（仓库根目录）：
#   sudo bash deploy/raspi/install_pi5.sh
#   sudo bash deploy/raspi/install_pi5.sh --no-torch          # 只装 onnx（快、省内存）
#   sudo bash deploy/raspi/install_pi5.sh --serial-port /dev/ttyACM0
#   bash deploy/raspi/install_pi5.sh --check-only             # 只静态检查（非 root 可跑）
#
# 关键行为：
#   * 检测 /proc/device-tree/model 是否为 "Raspberry Pi 5"；不是则自动回落旧脚本 install_pi.sh
#   * 默认安装 torch（三模型 Ensemble3）+ onnxruntime（快路径），--no-torch 可跳过
#   * --backend auto：有 torch → 三模型；没有 → onnx；**无 torch 也能启动**
#   * 同时启动：API(8321) + 看板 + PWA 静态(8080) + 串口推理 + 看门狗
# =============================================================================
set -euo pipefail

APP_DIR="${APP_DIR:-/opt/watchman}"
SERIAL_PORT="${SERIAL_PORT:-}"
WITH_TORCH=1
NO_APT=0
NO_UART=0
SKIP_VENV=0
NO_START=0
NO_GOVERNOR=0
CHECK_ONLY=0

log()  { echo "[install-pi5] $*"; }
warn() { echo "[install-pi5][warn] $*" >&2; }
die()  { echo "[install-pi5][error] $*" >&2; exit 1; }

while [ $# -gt 0 ]; do
  case "$1" in
    --app-dir)      APP_DIR="${2:?}"; shift 2 ;;
    --serial-port)  SERIAL_PORT="${2:?}"; shift 2 ;;
    --with-torch)   WITH_TORCH=1; shift ;;
    --no-torch)     WITH_TORCH=0; shift ;;
    --no-apt)       NO_APT=1; shift ;;
    --no-uart)      NO_UART=1; shift ;;
    --skip-venv)    SKIP_VENV=1; shift ;;
    --no-start)     NO_START=1; shift ;;
    --no-governor)  NO_GOVERNOR=1; shift ;;
    --check-only)   CHECK_ONLY=1; shift ;;
    -h|--help)      sed -n '2,22p' "$0"; exit 0 ;;
    *)              die "未知参数：$1（用 --help 查看）" ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
TOOLS_SRC="$SRC_DIR/csi_firmware/tools"
RAW_SRC="$TOOLS_SRC/raw"
WATCH_SRC="$SRC_DIR/watchman_seed"
APP_SRC="$SRC_DIR/app"

# ---------- 0. Pi 5 检测（非 Pi 5 回落旧脚本） ----------
IS_PI5=0
if [ -r /proc/device-tree/model ]; then
  MODEL="$(tr -d '\0' < /proc/device-tree/model)"
  case "$MODEL" in
    *"Raspberry Pi 5"*) IS_PI5=1 ;;
  esac
  log "设备型号: $MODEL"
else
  MODEL="(unknown)"
  warn "读不到 /proc/device-tree/model（非 Pi 环境？）"
fi

if [ "$IS_PI5" -eq 0 ] && [ "$CHECK_ONLY" -eq 0 ]; then
  warn "当前不是 Raspberry Pi 5（model=$MODEL），自动回落旧脚本 install_pi.sh"
  exec bash "$SCRIPT_DIR/install_pi.sh" "$@"
fi

# ---------- 1. 静态检查 ----------
missing=0
for f in \
  "$WATCH_SRC/seed_api.py" "$WATCH_SRC/seed_core.py" "$WATCH_SRC/static/index.html" \
  "$TOOLS_SRC/serial_live.py" "$TOOLS_SRC/config.py" "$TOOLS_SRC/ensemble3.py" \
  "$TOOLS_SRC/train_unified.py" "$TOOLS_SRC/unified_dataset.py" \
  "$TOOLS_SRC/seednet_model.py" "$TOOLS_SRC/cnn_model.py" \
  "$SCRIPT_DIR/infer_backend.py" "$SCRIPT_DIR/onnx_infer.py" \
  "$SCRIPT_DIR/calibrate_on_pi.py" "$SCRIPT_DIR/bench.py" \
  "$SCRIPT_DIR/requirements-pi.txt" \
  "$RAW_SRC/seednet_final.onnx" "$RAW_SRC/seednet_final.onnx.data" \
  "$RAW_SRC/seednet_final.pth" "$RAW_SRC/unified_model.pth" \
  "$RAW_SRC/onsite_head_super.npz" "$RAW_SRC/onsite_head_P03.npz" ; do
  if [ ! -f "$f" ]; then warn "缺少文件: $f"; missing=$((missing + 1)); fi
done
[ "$missing" -eq 0 ] || die "缺少 $missing 个必需文件，请确认在完整仓库中运行"

if [ -z "$SERIAL_PORT" ]; then
  for p in /dev/ttyUSB0 /dev/ttyACM0; do
    if [ -e "$p" ]; then SERIAL_PORT="$p"; break; fi
  done
fi
[ -n "$SERIAL_PORT" ] || SERIAL_PORT="/dev/ttyUSB0"

if [ "$CHECK_ONLY" -eq 1 ]; then
  log "静态检查通过；计划安装到 $APP_DIR（torch=$WITH_TORCH，串口=$SERIAL_PORT）"
  exit 0
fi

[ "$(id -u)" -eq 0 ] || die "需要 root：sudo bash $0"

# ---------- 2. apt 依赖 ----------
if [ "$NO_APT" -eq 0 ]; then
  log "apt 安装基础依赖…"
  apt-get update -qq || warn "apt-get update 失败（离线可加 --no-apt）"
  DEBIAN_FRONTEND=noninteractive apt-get install -y \
      python3-venv python3-pip curl libopenblas0 libopenblas-dev libgomp1 \
       >/dev/null || die "apt 安装失败"
  DEBIAN_FRONTEND=noninteractive apt-get install -y libatlas-base-dev >/dev/null 2>&1 \
      || warn "libatlas-base-dev 不可用（可忽略）"
fi

# ---------- 3. 用户 / 目录 ----------
id -u watchman >/dev/null 2>&1 || \
  useradd -r -m -d /var/lib/watchman -s /usr/sbin/nologin watchman
usermod -aG dialout watchman 2>/dev/null || warn "加入 dialout 失败"

mkdir -p "$APP_DIR/watchman_seed" "$APP_DIR/csi_firmware/tools/raw" \
         "$APP_DIR/watchman_seed/data" "$APP_DIR/app" "$APP_DIR/logs"

# ---------- 4. 复制代码 / 模型 / PWA ----------
log "复制 watchman_seed（API/看板）…"
cp -a "$WATCH_SRC/." "$APP_DIR/watchman_seed/"
rm -rf "$APP_DIR/watchman_seed/data" "$APP_DIR/watchman_seed/__pycache__"
mkdir -p "$APP_DIR/watchman_seed/data"

log "复制 tools/*.py（含 ensemble3 / unified / 模型定义）…"
find "$TOOLS_SRC" -maxdepth 1 -name '*.py' -exec cp -f {} "$APP_DIR/csi_firmware/tools/" \;
cp -f "$SCRIPT_DIR/infer_backend.py" "$SCRIPT_DIR/onnx_infer.py" \
      "$SCRIPT_DIR/calibrate_on_pi.py" "$SCRIPT_DIR/bench.py" \
      "$APP_DIR/csi_firmware/tools/"

log "复制模型（ONNX 两文件 + 三模型权重 + 现场头）…"
for f in seednet_final.onnx seednet_final.onnx.data seednet_final.pth \
         unified_model.pth onsite_head_super.npz onsite_head_P03.npz; do
  [ -f "$RAW_SRC/$f" ] && install -m 644 "$RAW_SRC/$f" "$APP_DIR/csi_firmware/tools/raw/"
done
for f in amp_baseline.json amp_baseline_onsite.json; do
  [ -f "$RAW_SRC/$f" ] && install -m 644 "$RAW_SRC/$f" "$APP_DIR/csi_firmware/tools/raw/"
done

log "复制 PWA 静态（8080）…"
if [ -d "$APP_SRC" ]; then
  cp -a "$APP_SRC/." "$APP_DIR/app/"
else
  warn "没有 app/ 目录，8080 只提供空目录（PWA 需先构建）"
fi

install -m 644 "$SCRIPT_DIR/requirements-pi.txt" "$APP_DIR/requirements-pi.txt"
install -m 644 "$SCRIPT_DIR/README-pi5.md" "$APP_DIR/README-pi5.md" 2>/dev/null || true
install -m 644 "$SCRIPT_DIR/README-pi.md"  "$APP_DIR/README-pi.md"  2>/dev/null || true
install -m 755 "$SCRIPT_DIR/watchdog.sh" "$APP_DIR/watchdog.sh"

# ---------- 5. venv + 依赖（onnx 必装，torch 可选） ----------
if [ "$SKIP_VENV" -eq 0 ]; then
  log "创建 venv…"
  python3 -m venv "$APP_DIR/venv" || die "venv 失败：请装 python3-venv"
  "$APP_DIR/venv/bin/pip" install --upgrade pip >/dev/null
  log "安装 requirements-pi.txt（onnxruntime / fastapi / uvicorn / pyserial / numpy / pydantic）…"
  "$APP_DIR/venv/bin/pip" install -r "$APP_DIR/requirements-pi.txt" \
      || die "pip 安装失败：检查网络；树莓派建议先换国内镜像"
  # uvicorn 性能组件（requirements 已含 [standard]，这里显式确认）
  "$APP_DIR/venv/bin/pip" install uvloop httptools >/dev/null 2>&1 \
      || warn "uvloop/httptools 安装失败（不影响启动）"
  if [ "$WITH_TORCH" -eq 1 ]; then
    log "安装 PyTorch CPU（ARM64，约 200-400 MB；失败可 --no-torch）…"
    if ! "$APP_DIR/venv/bin/pip" install torch --extra-index-url \
        https://download.pytorch.org/whl/cpu >/dev/null; then
      warn "torch 安装失败：自动切到 onnx-only（服务仍可启动）；稍后可手动重试"
      WITH_TORCH=0
    fi
  fi
fi

# ---------- 6. 环境文件 ----------
EXPECTED="onnx"
[ "$WITH_TORCH" -eq 1 ] && EXPECTED="torch"
cat > "$APP_DIR/watchman.env" <<EOF
# 守望 · Pi5 运行时环境（install_pi5.sh 生成）
WATCHMAN_ROOT=$APP_DIR
WATCHMAN_DATA_DIR=$APP_DIR/watchman_seed/data
WATCHMAN_STATE_FILE=$APP_DIR/watchman_seed/data/live_state.json
WATCHMAN_RAW=$APP_DIR/csi_firmware/tools/raw
WATCHMAN_SERIAL_PORT=$SERIAL_PORT
WATCHMAN_BACKEND=auto
WATCHMAN_EXPECTED_BACKEND=$EXPECTED
WATCHMAN_ROOM_HEAD=
OMP_NUM_THREADS=4
WATCHMAN_ORT_THREADS=4
PYTHONUNBUFFERED=1
EOF

# ---------- 7. systemd 服务 ----------
log "安装 systemd 服务（api / serial / app / watchdog）…"
for unit in watchman-api watchman-serial watchman-app watchman-watchdog; do
  sed -e "s|@APP_DIR@|$APP_DIR|g" -e "s|@SERIAL_PORT@|$SERIAL_PORT|g" \
      "$SCRIPT_DIR/$unit.service" > "/etc/systemd/system/$unit.service"
  chmod 644 "/etc/systemd/system/$unit.service"
done
chown -R watchman:watchman "$APP_DIR"
chmod 755 "$APP_DIR/watchdog.sh"

# ---------- 8. CPU governor / 串口 ----------
if [ "$NO_GOVERNOR" -eq 0 ] && command -v cpufreq-set >/dev/null 2>&1; then
  log "设置 CPU governor=performance（散热不足时建议改回 ondemand）"
  echo 'GOVERNOR="performance"' > /etc/default/
  systemctl restart  >/dev/null 2>&1 || true
  cpufreq-set -g performance >/dev/null 2>&1 || warn "cpufreq-set 失败（可能不支持）"
fi
if [ "$NO_UART" -eq 0 ] && command -v raspi-config >/dev/null 2>&1; then
  log "设置 UART：raspi-config nonint do_serial 1"
  raspi-config nonint do_serial 1 || warn "raspi-config 串口设置失败（USB 板不受影响）"
fi

# ---------- 9. 后端自检 ----------
if [ -x "$APP_DIR/venv/bin/python" ]; then
  log "后端自检（auto：torch 可用则三模型，否则 onnx）…"
  ( cd "$APP_DIR/csi_firmware/tools" && \
    "$APP_DIR/venv/bin/python" serial_live.py --backend auto --backend-check ) \
    || die "后端自检失败：看上方报错（模型/依赖/串口）"
fi

systemctl daemon-reload

# ---------- 10. 启动 ----------
if [ "$NO_START" -eq 0 ]; then
  log "启用并启动 4 个服务…"
  systemctl enable watchman-api watchman-serial watchman-app watchman-watchdog >/dev/null 2>&1 || true
  systemctl restart watchman-api
  systemctl restart watchman-serial
  systemctl restart watchman-app
  systemctl restart watchman-watchdog
  ok=0
  for _ in $(seq 1 30); do
    if curl -fsS --max-time 2 http://127.0.0.1:8321/health >/tmp/watchman_health.json 2>/dev/null; then
      ok=1; break
    fi
    sleep 1
  done
  if [ "$ok" -eq 1 ]; then
    log "API 正常：$(cat /tmp/watchman_health.json | head -c 400)"
  else
    warn "API 未就绪：journalctl -u watchman-api -n 50 --no-pager"
  fi
  curl -fsS --max-time 2 http://127.0.0.1:8080/ >/dev/null 2>&1 \
    && log "PWA 8080 正常" || warn "PWA 8080 未就绪：journalctl -u watchman-app -n 30"
  curl -fsS --max-time 2 http://127.0.0.1:8321/api/state >/dev/null 2>&1 \
    && log "串口状态已更新（/api/state 可读）" || warn "暂无串口状态：检查 RX 板与 /dev/ttyUSB0"
else
  log "已跳过启动（--no-start）"
fi

IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
[ -n "$IP" ] || IP="<Pi5-IP>"
cat <<EOF

============================================================
 守望 · 树莓派 5 安装完成
------------------------------------------------------------
 安装目录 : $APP_DIR
 串口     : $SERIAL_PORT
 后端预期 : $EXPECTED（auto：torch→Ensemble3，否则 onnx）
 看板     : http://$IP:8321/
 PWA      : http://$IP:8080/
 日志     : journalctl -u watchman-serial -f
            journalctl -u watchman-api -f
 校准     : cd $APP_DIR/csi_firmware/tools
            $APP_DIR/venv/bin/python calibrate_on_pi.py --port $SERIAL_PORT --room 主卧
 温度     : vcgencmd measure_temp && vcgencmd get_throttled
============================================================
EOF
