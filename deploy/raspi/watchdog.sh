#!/usr/bin/env bash
# 守望 · 看门狗：每 30 秒检查 /api/state 的 ts 是否在 60 秒内
#   * 超时 → 重启 watchman-serial
#   * 连续 3 次失败 → 重启服务链（watchman-api + watchman-serial）
#   * 额外检查：backend_info.json 里的 backend 是否与预期一致、onnxruntime 线程是否生效
# 日志统一进 journald：journalctl -u watchman-watchdog -f
#
# 环境变量（systemd unit 已设好默认值）：
#   WATCHMAN_API=http://127.0.0.1:8321
#   WATCHMAN_INTERVAL=30          检查间隔（秒）
#   WATCHMAN_MAX_AGE=60           状态允许的最大年龄（秒）
#   WATCHMAN_MAX_FAILS=3          连续失败次数阈值
#   WATCHMAN_EXPECTED_BACKEND=    期望后端（torch/onnx；空=不检查）
#   WATCHMAN_ORT_THREADS=4        期望的 onnxruntime 线程数
#   WATCHMAN_BACKEND_INFO=        后端信息文件（默认 $WATCHMAN_DATA_DIR/backend_info.json）
#   WATCHDOG_ONCE=1               只检查一次（测试用，退出码 0=全正常）
#   WATCHMAN_DRY_RUN=1            只打印、不真的 systemctl restart（测试用）
set -u

API="${WATCHMAN_API:-http://127.0.0.1:8321}"
MAX_AGE="${WATCHMAN_MAX_AGE:-60}"
INTERVAL="${WATCHMAN_INTERVAL:-30}"
MAX_FAILS="${WATCHMAN_MAX_FAILS:-3}"
EXPECTED="${WATCHMAN_EXPECTED_BACKEND:-}"
THREADS="${WATCHMAN_ORT_THREADS:-${OMP_NUM_THREADS:-4}}"
DATA_DIR="${WATCHMAN_DATA_DIR:-/opt/watchman/watchman_seed/data}"
INFO_FILE="${WATCHMAN_BACKEND_INFO:-$DATA_DIR/backend_info.json}"
PY="${WATCHMAN_PY:-python3}"
ONCE="${WATCHDOG_ONCE:-0}"
DRY="${WATCHMAN_DRY_RUN:-0}"
fails=0
last_backend_status=""

log() { echo "[watchdog $(date '+%F %T')] $*"; }

restart_unit() {
  if [ "$DRY" = "1" ]; then
    log "(dry-run) systemctl restart $*"
  else
    systemctl restart "$@" || log "systemctl restart $* 失败（退出码 $?）"
  fi
}

state_age() {
  local body ts now then_ts
  body="$(curl -fsS --max-time 5 "$API/api/state" 2>/dev/null || true)"
  ts="$(printf '%s' "$body" | sed -n 's/.*"ts"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' | head -n1)"
  if [ -z "$ts" ]; then
    echo 999999
    return
  fi
  now="$(date +%s)"
  then_ts="$(date -d "$ts" +%s 2>/dev/null || echo 0)"
  if [ "$then_ts" -le 0 ]; then
    echo 999999
  else
    echo $((now - then_ts))
  fi
}

# 返回 0=正常；1=后端/线程不符；2=信息文件缺失/无法解析
check_backend() {
  [ -z "$EXPECTED" ] && return 0
  if [ ! -f "$INFO_FILE" ]; then
    echo "MISSING $INFO_FILE"
    return 2
  fi
  "$PY" - "$INFO_FILE" "$EXPECTED" "$THREADS" <<'PY'
import json, sys
try:
    with open(sys.argv[1], encoding="utf-8") as f:
        d = json.load(f)
except Exception as e:
    print("PARSE_ERROR", e)
    sys.exit(2)
exp = sys.argv[2]
th = int(sys.argv[3])
backend = d.get("backend")
ensemble = d.get("ensemble")
threads = d.get("threads") or 0
print(f"backend={backend} ensemble={ensemble} threads={threads} reason={d.get('reason')}")
bad = []
if backend != exp:
    bad.append(f"backend={backend} != expected={exp}")
if threads and threads != th:
    bad.append(f"threads={threads} != expected={th}")
if bad:
    print("MISMATCH: " + "; ".join(bad))
    sys.exit(1)
sys.exit(0)
PY
}

if [ "$ONCE" = "1" ]; then
  age="$(state_age)"
  rc=0
  if [ "$age" -ge 0 ] && [ "$age" -le "$MAX_AGE" ]; then
    log "state OK age=${age}s (<= ${MAX_AGE}s)"
  else
    log "state STALE age=${age}s (> ${MAX_AGE}s) -> watchman-serial 需要重启"
    rc=1
  fi
  if [ -n "$EXPECTED" ]; then
    out="$(check_backend)"; brc=$?
    log "backend check: $out"
    [ "$brc" -eq 0 ] || rc=1
  fi
  exit "$rc"
fi

log "启动：API=${API} interval=${INTERVAL}s max_age=${MAX_AGE}s max_fails=${MAX_FAILS} expected=${EXPECTED:-any}"
while true; do
  sleep "$INTERVAL"
  age="$(state_age)"
  if [ "$age" -ge 0 ] && [ "$age" -le "$MAX_AGE" ]; then
    fails=0
  else
    fails=$((fails + 1))
    log "状态过期 age=${age}s（连续失败 ${fails}/${MAX_FAILS}）→ restart watchman-serial"
    restart_unit watchman-serial
    if [ "$fails" -ge "$MAX_FAILS" ]; then
      log "连续 ${fails} 次失败 → 重启服务链 watchman-api + watchman-serial"
      restart_unit watchman-api
      sleep 3
      restart_unit watchman-serial
      fails=0
    fi
  fi
  # 后端/线程检查（只在状态变化时打日志，避免刷屏）
  if [ -n "$EXPECTED" ]; then
    out="$(check_backend)"; brc=$?
    if [ "$brc" -ne 0 ] || [ "$out" != "$last_backend_status" ]; then
      log "backend check: $out"
      last_backend_status="$out"
    fi
  fi
done
