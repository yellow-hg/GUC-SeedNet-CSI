# 守望 · 推送方案（微信 / 短信 / Web Push）

> 目标：跌倒告警能在 30 秒内出现在家属手机上。
> 边界：**只写方案与接口，不接任何付费服务**；所有通道缺省关闭，未配置时只写日志，不影响主流程。
> 现有后端实现：`watchman_seed/notify.py`（`notify` / `notify_fall` / `notify_drift` / `notify_escalation`）。

---

## 0. 触发点（后端已经有的）

跌倒告警走的是三级状态机，只有 `CONFIRMED` 才会推：

```
WATCH（单模型判跌，观察）
  └─ 60 s 内未恢复 → CONFIRMED → notify.notify_fall(r)      ← 第一次推送
        └─ 再 60 s 未确认（/alert/ack） → ESCALATED → notify.notify_escalation()
```

对应代码：`seed_api.py` 的 `POST /predict` → `AlertManager.update()` → `fall_alarm` / `fall_escalation`
写入见证链，并调用 `notify.*`。APP 端点「我知道了」→ `POST /alert/ack` 停止升级。

**推送内容的最小集**（不要在通知里放姓名/房间/置信度）：

| 字段 | 示例 | 说明 |
|---|---|---|
| `title` | `守望提醒` | 固定，不带人名 |
| `body` | `家里有新的情况，请打开查看` | 不带"跌倒"字样也可，由 APP 打开后展示 |
| `url` | `./index.html` | 深链，打开即首页 |
| `tag` | `watchman-alert` | 同 tag 覆盖，避免刷屏 |

> 若客户明确要求通知里写"疑似跌倒"，可以写 **"疑似跌倒，请查看"**，但仍不带姓名、房间、时间以外的信息。

---

## 1. Web Push（PWA 原生，推荐先做）

### 1.1 前置条件
- **HTTPS** 或 `localhost`（Service Worker / Push API 的硬要求）。局域网 HTTP 不行。
- 浏览器：Chrome/Edge（Android、桌面）支持；iOS 16.4+ 的 Safari 支持"添加到主屏幕"后的 Web Push。
- 需要一对 **VAPID 密钥**（自己生成，不依赖任何付费服务）。

生成密钥（一次性）：
```bash
python -c "from py_vapid import Vapid01; v=Vapid01(); v.generate_keys(); print(v.private_key_urlsafe); print(v.public_key_urlsafe)"
# 或 node: npx web-push generate-vapid-keys
```

### 1.2 前端
```js
// 在设置页/首页点“开启通知”时调用
const reg = await navigator.serviceWorker.ready;
const sub = await reg.pushManager.subscribe({
  userVisibleOnly: true,
  applicationServerKey: urlBase64ToUint8Array(PUBLIC_KEY)
});
await fetch('http://<服务器>:8321/push/subscribe', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({ room: '主卧', subscription: sub })
});
```

### 1.3 后端接口（**待实现**，规格如下）
```
POST /push/subscribe
  body: { "room": "主卧", "subscription": { "endpoint": "...", "keys": {"p256dh":"...","auth":"..."} } }
  200:  { "ok": true, "id": "..." }

POST /push/unsubscribe
  body: { "endpoint": "..." }
  200:  { "ok": true }

POST /push/test
  200:  { "ok": true, "sent": 1 }
```
发送逻辑（伪代码）：
```python
from pywebpush import webpush, WebPushException
def push_fall(subscription):
    webpush(subscription_info=subscription,
            data=json.dumps({"title":"守望提醒",
                             "body":"家里有新的情况，请打开查看",
                             "url":"./index.html#fall"}),
            vapid_private_key=VAPID_PRIVATE,
            vapid_claims={"sub": "mailto:admin@example.com"})
```

### 1.4 Service Worker
已内置（`app/service-worker.js`）：
- `push` → `showNotification`，只显示标题 + "请查看"；
- `notificationclick` → 聚焦已有窗口或 `openWindow('./index.html')`。

### 1.5 已知限制
- iOS 必须"添加到主屏幕"后才支持 Web Push；
- 国内 Android 部分 ROM 会杀后台，推送到达率不保证；
- 需要 HTTPS 证书（可用内网自签，但要在手机上信任）。

---

## 2. 微信（两种，均已在 `notify.py` 实现）

### 2.1 企业微信群机器人（最简单，5 分钟）
1. 企业微信群 → 群设置 → 添加机器人 → 复制 Webhook。
2. 写入 `watchman_seed/notify_config.json`：
```json
{ "wecom_webhook": "https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=xxxxxxxx" }
```
3. 接口（`notify._send_wecom` 已实现）：
```
POST <webhook>
{"msgtype":"text","text":{"content":"【守望】🚨 守望：检测到疑似跌倒\n时间 ... 请立即确认老人安全！"}}
```
4. 优点：不需要认证公众号、不需要用户 openid；缺点：只能发到群，不能私聊。

### 2.2 Server酱（个人微信，最简单）
1. https://sct.ftqq.com 微信扫码 → 复制 SendKey（免费额度足够试点）。
2. 配置：
```json
{ "serverchan_sendkey": "SCTxxxxxxxx" }
```
3. 接口（`notify._send_serverchan` 已实现）：
```
POST https://sctapi.ftqq.com/<SendKey>.send
title=守望：检测到疑似跌倒&desp=...
```
4. 优点：直达个人微信；缺点：第三方服务，需向其披露消息内容（**只发"请查看"，不发原始数据**）。

### 2.3 微信服务号模板消息（要认证服务号，二期再做）
```
POST https://api.weixin.qq.com/cgi-bin/message/template/send?access_token=ACCESS_TOKEN
{
  "touser": "<openid>",
  "template_id": "<模板ID>",
  "url": "https://<你的域名>/app/index.html",
  "data": {
    "first":   {"value": "家里有新的情况"},
    "keyword1":{"value": "疑似跌倒"},
    "keyword2":{"value": "{{时间}}"},
    "remark":  {"value": "请打开守望查看"}
  }
}
```
前置：认证服务号、模板审核、用户 openid 绑定（扫码/关注）、服务器 IP 白名单、access_token 缓存（7200 s）。
**成本**：认证年费（企业主体），不接免费通道就无法绕开。

---

## 3. 短信 / 电话（预留 hook，不接付费）

`notify.py` 已留接口，配置即启用，未配置只写日志：

```json
{
  "phone_hook_url": "https://your-gateway/call",
  "phone_hook_token": "xxx",
  "sms_hook_url":   "https://your-gateway/sms",
  "sms_hook_token": "xxx"
}
```

后端调用（`notify_escalation` 已实现）：
```
POST <phone_hook_url>
Authorization: Bearer <token>
{"source":"watchman","event":"fall_escalation","room":"主卧",
 "ts":"2026-11-19T16:02:18","activity":"跌倒","conf":0.93,
 "level":"ESCALATED","age_s":120,"channel":"phone"}
```
对接哪家网关由客户决定（阿里云短信、腾讯云短信、Twilio、运营商中间号均可），**本项目不代接、不代付**。

---

## 4. 推荐组合（试点期）

| 场景 | 通道 | 原因 |
|---|---|---|
| 家属个人 | **企业微信群机器人**（家人建一个群）+ PWA 首页 | 零成本、到达快、可多人 |
| 机构值班室 | 企业微信 webhook + 看板 | 值班手机/大屏都能收 |
| 升级告警（120 s 未确认） | 短信 hook（客户自备网关） | 比推送更"响" |
| 海外/隐私敏感 | Web Push（自建 VAPID） | 不经过第三方 |

---

## 5. 隐私红线（与《合规与法律风险评估》一致）

1. 通知里**不放**：老人姓名、房间号、原始波形、置信度、模型名。
2. 第三方通道（Server酱/企微）**只接收**"有情况，请查看"级别的最小文本。
3. 推送订阅信息（endpoint/keys）属个人信息，需与用户签署的同意书范围一致，支持退订即删除。
4. 不做"自动拨打 120"：急救决策必须由人做。
5. 所有推送事件写入见证链（`fall_alarm` / `fall_escalation`），便于事后核对"是否真的推了"。

---

## 6. 测试方法（不接真服务也能验）

```bash
# 1) 只写日志模式（默认）
python -c "import notify; notify.notify('自测','这是一条测试消息',throttle_s=0)"

# 2) 企业微信 webhook（填自己的测试群）
python -c "import notify; print(notify.notify_fall({'ts':'2026-11-19T16:00:00','final_activity':'跌倒','conf':0.93,'fall_state':'CONFIRMED'}))"

# 3) 检查节流：30 秒内第二次应返回 False
```

*push.md · v1.0 · 2026-11-19*
