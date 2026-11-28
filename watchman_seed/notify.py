# -*- coding: utf-8 -*-
r"""
守望 · 通知模块（跌倒/漂移告警推送到微信）

三种通道（配置 notify_config.json 任选，全部缺省 = 仅日志）：
  ① Server酱（最简单，微信服务号推送个人）
     notify_config.json: {"serverchan_sendkey": "SCTxxxx"}
  ② 企业微信群机器人 webhook
     notify_config.json: {"wecom_webhook": "https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=xxx"}
  ③ 仅日志（缺省）

节流：同类告警 60 秒内只发一次，防轰炸。
"""
import os, sys, json, time, threading
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
CFG_PATH = os.path.join(HERE, "notify_config.json")
_last_sent = {"fall": 0.0, "drift": 0.0, "event": 0.0}
_lock = threading.Lock()


def _load_cfg() -> dict:
    if os.path.exists(CFG_PATH):
        return json.load(open(CFG_PATH, encoding="utf-8"))
    return {}


def _send_serverchan(title, msg, key):
    url = f"https://sctapi.ftqq.com/{key}.send"
    data = urllib.parse.urlencode({"title": title, "desp": msg}).encode()
    req = urllib.request.Request(url, data=data)
    urllib.request.urlopen(req, timeout=10)


def _send_wecom(title, msg, webhook):
    body = json.dumps({"msgtype": "text",
                       "text": {"content": f"【守望】{title}\n{msg}"}}).encode()
    req = urllib.request.Request(
        webhook, data=body,
        headers={"Content-Type": "application/json"})
    urllib.request.urlopen(req, timeout=10)


def notify(title: str, msg: str, kind: str = "event",
           throttle_s: float = 60.0) -> bool:
    """发通知；带节流。返回是否真正发出（False=被节流或未配置）"""
    now = time.time()
    with _lock:
        if now - _last_sent.get(kind, 0) < throttle_s:
            return False
        _last_sent[kind] = now
    cfg = _load_cfg()
    sent = False
    try:
        if cfg.get("serverchan_sendkey"):
            _send_serverchan(title, msg, cfg["serverchan_sendkey"])
            sent = True
        if cfg.get("wecom_webhook"):
            _send_wecom(title, msg, cfg["wecom_webhook"])
            sent = True
    except Exception as e:
        print(f"[notify] 发送失败: {e}")
    print(f"[notify] {title} | {msg} | 已发={sent}")
    return sent


def notify_fall(r: dict) -> bool:
    """跌倒告警（CONFIRMED 级，节流 30 秒）"""
    return notify(
        "🚨 守望：检测到疑似跌倒",
        f"时间 {r.get('ts')}  动作={r.get('final_activity')}  "
        f"置信={r.get('conf')}  跌倒状态={r.get('fall_state')}\n"
        f"请立即确认老人安全！",
        kind="fall", throttle_s=30.0)


def notify_drift(r: dict) -> bool:
    """漂移告警（节流 10 分钟）"""
    return notify(
        "📡 守望：环境漂移，建议重新校准",
        f"漂移距离={r.get('drift')}（阈值 0.15）。"
        f"请让所有人离开房间，重跑空场基线。",
        kind="drift", throttle_s=600.0)


# ==========================================================================
# 电话 / 短信：预留 hook（不接第三方付费服务，只留接口与文档）
#   notify_config.json 可配：
#     {"phone_hook_url": "https://your-gateway/call", "phone_hook_token": "xxx",
#      "sms_hook_url":   "https://your-gateway/sms", "sms_hook_token":   "xxx"}
#   未配置 = 只写日志（[notify] 电话接口未配置（预留）），不影响主流程。
# ==========================================================================
def _post_hook(url: str, payload: dict, token: str = "", timeout: float = 8.0) -> bool:
    body = json.dumps(payload, ensure_ascii=False).encode()
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = "Bearer " + token
    req = urllib.request.Request(url, data=body, headers=headers)
    urllib.request.urlopen(req, timeout=timeout)
    return True


def notify_escalation(room: str, info: dict) -> dict:
    """升级告警（CONFIRMED 后 60 s 未处理）：调电话/短信 hook；未配置则仅日志。"""
    cfg = _load_cfg()
    payload = {"source": "watchman", "event": "fall_escalation", "room": room,
               "ts": info.get("ts") or time.strftime("%Y-%m-%dT%H:%M:%S"),
               "activity": info.get("final_activity"), "conf": info.get("conf"),
               "level": info.get("level"), "age_s": info.get("age_s")}
    result = {"phone": False, "sms": False, "configured": False}
    for kind, url_key, tok_key in (("phone", "phone_hook_url", "phone_hook_token"),
                                   ("sms", "sms_hook_url", "sms_hook_token")):
        url = cfg.get(url_key)
        if not url:
            print(f"[notify] {kind} 接口未配置（预留）: {room} 升级告警")
            continue
        result["configured"] = True
        try:
            _post_hook(url, {**payload, "channel": kind}, cfg.get(tok_key, ""))
            result[kind] = True
        except Exception as e:
            print(f"[notify] {kind} hook 失败: {e}")
    print(f"[notify] 升级告警 room={room} level={payload['level']} -> {result}")
    return result


if __name__ == "__main__":
    print("配置文件:", CFG_PATH, "存在" if os.path.exists(CFG_PATH) else "不存在（仅日志模式）")
    notify("守望自测", "通知模块自测消息", kind="event", throttle_s=0)
