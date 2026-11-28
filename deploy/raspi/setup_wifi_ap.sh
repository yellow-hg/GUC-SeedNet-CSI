#!/usr/bin/env bash
# =============================================================================
# 守望 · 无路由器时把树莓派配成 Wi-Fi 热点（手机直连看板）
#
# 用法：
#   sudo bash deploy/raspi/setup_wifi_ap.sh                 # 默认 WatchmanPi / watchman1234
#   sudo bash deploy/raspi/setup_wifi_ap.sh MyPi MyPass123  # 自定义 SSID / 密码（≥8 位）
#   IFACE=wlan0 bash deploy/raspi/setup_wifi_ap.sh
#
# 说明：
#   * Bookworm 默认用 NetworkManager；本脚本用 nmcli 开热点，最简单、无需装 hostapd
#   * 开热点后树莓派自己的 Wi-Fi 会断开原来的路由器（有线 eth0 不受影响）
#   * 看板仍然监听 0.0.0.0:8321，手机连热点后访问 http://<热点IP>:8321/
# =============================================================================
set -euo pipefail

SSID="${1:-WatchmanPi}"
PASS="${2:-watchman1234}"
IFACE="${IFACE:-wlan0}"
PORT="${WATCHMAN_PORT:-8321}"

log()  { echo "[wifi-ap] $*"; }
die()  { echo "[wifi-ap][error] $*" >&2; exit 1; }

[ "$(id -u)" -eq 0 ] || die "需要 root：sudo bash $0"
if [ "${#PASS}" -lt 8 ]; then
  die "热点密码至少 8 位（当前 ${#PASS} 位）"
fi
command -v nmcli >/dev/null 2>&1 || die "未找到 nmcli。请确认系统是 Bookworm（NetworkManager），或改用 hostapd 方案"
command -v ip >/dev/null 2>&1 || true

log "打开 Wi-Fi 射频"
nmcli radio wifi on

log "创建热点 SSID=$SSID（网卡 $IFACE）"
# 已存在同名热点则先删掉，保证密码/SSID 是最新的
if nmcli -t -f NAME connection show | grep -qx "$SSID"; then
  nmcli connection delete "$SSID" >/dev/null 2>&1 || true
fi
nmcli device wifi hotspot ifname "$IFACE" ssid "$SSID" password "$PASS" \
  || die "创建热点失败：确认无线网卡存在且未被禁用（rfkill list）"

# 让热点开机自动恢复（断电重启也能用）
CONN="$(nmcli -g GENERAL.CONNECTION device show "$IFACE" 2>/dev/null | head -n1)"
if [ -n "$CONN" ]; then
  nmcli connection modify "$CONN" connection.autoconnect yes >/dev/null 2>&1 || true
  log "已设置开机自动连接：$CONN"
fi

# 取热点 IP（不同 NetworkManager 版本可能是 10.42.0.1）
IP="$(nmcli -g IP4.ADDRESS device show "$IFACE" 2>/dev/null | head -n1 | cut -d/ -f1)"
[ -n "$IP" ] || IP="10.42.0.1"

cat <<EOF

============================================================
 热点已开启
------------------------------------------------------------
 SSID     : $SSID
 密码     : $PASS
 看板地址 : http://$IP:$PORT/
 停止热点 : sudo nmcli connection down "$CONN"  （或重启后自动恢复）
 恢复上网 : sudo nmcli device wifi connect <你的路由器SSID> password <密码>
============================================================

提示：
  1) 手机连上热点后，浏览器打开上面的看板地址即可（无需外网）。
  2) 热点模式下 Pi 不能同时连家里的路由器；需要外网时请插网线或关热点。
  3) 更换密码：重跑本脚本，参数传新的 SSID/密码。
EOF
