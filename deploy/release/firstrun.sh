#!/usr/bin/env bash
# =============================================================================
# 守望 · 首次开机自动安装（放在 SD 卡 bootfs 分区，配合 Raspberry Pi Imager）
#
# 放置方式（二选一）：
#   A. 懒人路径：把本文件放到 bootfs 根目录，文件名必须是 firstrun.sh，
#      并把 watchman-pi5-v3.0.tar.gz 也放在 bootfs 根目录。
#      （如果 Imager 已生成 firstrun.sh，用本文件覆盖它）
#   B. 已解压目录：把 watchman-pi5-v3.0/ 整个目录放到 bootfs 根目录。
#
# 原理：Raspberry Pi Imager 的“设置”会写 firstrun.sh 并在 cmdline.txt 里加
#       systemd.run=/boot/firmware/firstrun.sh；本脚本利用这个入口自动安装。
#       安装完成后会删除自身与 cmdline 里的 systemd.run，避免每次开机重装。
#
# 日志：安装过程同时写到 bootfs 的 watchman-firstrun.log（可用 PC 直接查看）
# 退出码：始终 0（失败也只写日志），避免系统进入 emergency 模式
# =============================================================================
set -u

BOOTDIR="/boot/firmware"
[ -d "$BOOTDIR" ] || BOOTDIR="/boot"
LOG="$BOOTDIR/watchman-firstrun.log"
PKG_NAME="watchman-pi5-v3.0"
SRC_DIR="/opt/watchman-src"
APP_DIR="${APP_DIR:-/opt/watchman}"
STATE="/opt/watchman/.firstrun_done"

exec > >(tee -a "$LOG" 2>&1) 2>&1
echo ""
echo "============================================================"
echo " 守望 · 首次开机自动安装  $(date '+%F %T')"
echo " boot=$BOOTDIR  包=$PKG_NAME"
echo "============================================================"

if [ -e "$STATE" ]; then
  echo "[firstrun] 已安装过（$STATE），跳过。"
  exit 0
fi
if [ "$(id -u)" -ne 0 ]; then
  echo "[firstrun][warn] 非 root，退出"
  exit 0
fi

# ---------- 1. 等网络（pip 需要外网；最多 180 秒） ----------
echo "[firstrun] 等待网络（最多 180 秒）…"
ok=0
for i in $(seq 1 60); do
  if getent hosts deb.debian.org >/dev/null 2>&1 || ping -c1 -W2 1.1.1.1 >/dev/null 2>&1; then
    ok=1; break
  fi
  sleep 3
done
if [ "$ok" -ne 1 ]; then
  echo "[firstrun][error] 180 秒内没有网络。"
  echo "  下一步：用网线或重新配置 WiFi，然后在本机执行："
  echo "    sudo tar xzf /boot/firmware/$PKG_NAME.tar.gz -C /opt/watchman-src"
  echo "    cd $SRC_DIR/$PKG_NAME && sudo bash install.sh"
  exit 0
fi
echo "[firstrun] 网络已就绪"

# ---------- 2. 找包（tar.gz 优先；也支持已解压目录） ----------
TARBALL=""
for f in "$BOOTDIR/$PKG_NAME.tar.gz" "$BOOTDIR"/watchman-pi5-*.tar.gz; do
  [ -f "$f" ] && TARBALL="$f" && break
done
DIRSRC=""
[ -d "$BOOTDIR/$PKG_NAME" ] && DIRSRC="$BOOTDIR/$PKG_NAME"

mkdir -p "$SRC_DIR"
if [ -n "$TARBALL" ]; then
  echo "[firstrun] 解包 $TARBALL → $SRC_DIR"
  rm -rf "$SRC_DIR/$PKG_NAME"
  tar xzf "$TARBALL" -C "$SRC_DIR" || {
    echo "[firstrun][error] 解包失败：文件可能拷贝不完整（对比大小/重新拷贝）"
    exit 0
  }
elif [ -n "$DIRSRC" ]; then
  echo "[firstrun] 复制目录 $DIRSRC → $SRC_DIR"
  rm -rf "$SRC_DIR/$PKG_NAME"
  cp -a "$DIRSRC" "$SRC_DIR/" || {
    echo "[firstrun][error] 复制失败（bootfs 空间不足？）"
    exit 0
  }
else
  echo "[firstrun][error] bootfs 里找不到 $PKG_NAME.tar.gz 或 $PKG_NAME/ 目录"
  echo "  请把发行包放到 $BOOTDIR 根目录后重启，或手动安装。"
  exit 0
fi

PKGROOT="$SRC_DIR/$PKG_NAME"
[ -f "$PKGROOT/install.sh" ] || { echo "[firstrun][error] 包里没有 install.sh"; exit 0; }

# ---------- 3. 安装 ----------
echo "[firstrun] 开始安装（首次 5-15 分钟）…"
( cd "$PKGROOT" && bash install.sh --app-dir "$APP_DIR" --serial-port "${SERIAL_PORT:-/dev/ttyUSB0}" )
rc=$?
echo "[firstrun] install.sh 退出码: $rc"

# ---------- 4. 结束信息 ----------
HOST="$(hostname 2>/dev/null || echo watchman)"
IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
if [ "$rc" -eq 0 ]; then
  mkdir -p "$(dirname "$STATE")"
  date '+%F %T' > "$STATE"
  echo ""
  echo "============================================================"
  echo " 安装完成！重启后打开："
  echo "   看板：http://${HOST}.local:8321/"
  echo "   PWA ：http://${HOST}.local:8080/"
  echo "   API ：http://${HOST}.local:8321/health"
  [ -n "$IP" ] && echo "   本机：http://$IP:8321/"
  echo " 默认账号＝烧录时设置的用户名，没有默认密码。"
  echo "============================================================"
else
  echo "[firstrun][error] 安装失败（exit=$rc）。可执行："
  echo "  sudo journalctl -u watchman-serial -n 100 --no-pager"
  echo "  cd $PKGROOT && sudo bash install.sh --no-torch   # 无 torch 再试"
fi

# ---------- 5. 清理：避免每次开机重装 ----------
if [ -f "$BOOTDIR/firstrun.sh" ]; then
  rm -f "$BOOTDIR/firstrun.sh" 2>/dev/null || true
fi
CMDLINE="$BOOTDIR/cmdline.txt"
if [ -f "$CMDLINE" ]; then
  cp -f "$CMDLINE" "$CMDLINE.bak" 2>/dev/null || true
  sed -i 's/ *systemd\.run=[^ ]*//g; s/ *systemd\.run_success_action=[^ ]*//g; s/ *systemd\.run_failure_action=[^ ]*//g; s/ *systemd\.unit=kernel-command-line\.target//g' "$CMDLINE" 2>/dev/null || true
fi
echo "[firstrun] 清理完成；日志保存在 $LOG"
echo "[firstrun] 完成后系统可能自动重启；若没有，请手动 sudo reboot"
exit 0
