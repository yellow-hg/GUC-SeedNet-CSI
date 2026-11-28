# 守望 · 跨网络 MQTT 架构与安全说明

> 适用：Android APP（`com.watchman.app`）、Pi 发布端（`watchman_seed/mqtt_publish_state.py`）、
> 自有/公共 MQTT broker。目标：**不同网络下，手机也能看 Pi 的实时状态，且不需要端口映射。**

## 1. 为什么需要双通道

| 通道 | 路径 | 适用 | 优点 | 限制 |
|---|---|---|---|---|
| 局域网 REST | APP → `http://<Pi>:8321/api/state` | 同一 Wi-Fi / Pi 热点 | 简单、低延迟、1 秒轮询 | 跨网需公网 IP/端口映射/NAT 穿透 |
| MQTT over TLS | Pi → broker → APP | 任何网络（4G/异地） | 天然穿透 NAT、无需端口映射、可多端订阅 | 依赖 broker；公共 broker 不安全 |

APP 设置页二选一；REST 用于调试，MQTT 用于远程。两者 payload 完全同构：
即 `/api/state` 的 JSON。

## 2. 架构

```mermaid
flowchart LR
    subgraph 家里 / 机构
      ESP[ESP32-S3 RX<br/>CSI 串口] -->|USB| PI[Pi 5<br/>watchman-serial]
      PI -->|写状态| STATE[(data/live_state.json)]
      PI -->|FastAPI :8321| API[/api/state JSON/]
      API --> PUB[mqtt_publish_state.py<br/>QoS1 / TLS]
    end
    PUB -->|8883 TLS| BROKER[(MQTT Broker<br/>自建 EMQX/Mosquitto<br/>或公共 broker.emqx.io)]
    BROKER -->|订阅 topic| APP[Android APP<br/>mqtt_client / QoS1]
    PHONE[同网手机] -->|REST 1s| API
```

- Pi 端：`mqtt_publish_state.py` 每秒读 `/api/state`，`client.publish(topic, json, qos=1)`。
- Broker：只做转发，不解析业务数据。
- APP：订阅同一 topic；收到后按 `WatchState.fromJson` 渲染（9 类 probs9 / votes / fall_state）。

## 3. Topic 与 payload 约定

- Topic 模板：`watchman/<deviceId>/state`
  - 演示：`watchman/demo/state`
  - 生产建议：`watchman/<随机不可猜 token>/state`（例如 `watchman/7f3a9c2e/state`）
- QoS：1（至少一次；APP 侧按 `ts` 去重）
- Retain：**建议 false**（避免新订阅者立即看到过期状态；如需“最后状态”可开 retain，
  但必须配合 `ts` 判断新鲜度）
- Payload（与 `/api/state` 同构，字段可缺省，APP 容错）：

```json
{
  "ts": "2026-11-19T22:30:00",
  "presence": true,
  "final_activity": "行走",
  "conf": 0.8123,
  "abstain": false,
  "agreement": 0.667,
  "votes": [
    {"model": "A_super9", "class": "行走", "conf": 0.81},
    {"model": "B_p03", "class": "行走", "conf": 0.66},
    {"model": "C_unified", "class": "转身", "conf": 0.42}
  ],
  "probs9": {"无人": 0.02, "行走": 0.81, "跑步": 0.03, "转身": 0.06,
             "跳跃": 0.01, "挥手": 0.02, "蹲下": 0.01, "跌倒": 0.02, "坐着": 0.02},
  "fall_state": "NONE",
  "ratio": 0.78,
  "amp_mean": 7.1,
  "drift": 0.03,
  "route": "ensemble3"
}
```

> 注意：`mqtt_client` 的 `MqttClientPayloadBuilder.addString()` 实际是 **UTF-16**
> 编码，中文会坏；本项目一律用 `addUTF8String`（APP 只订阅，Pi 用 paho 默认 UTF-8）。

## 4. 安全说明（必读）

### 4.1 公共 broker 只能演示

`ssl://broker.emqx.io:8883` 是 EMQX 提供的**公开测试服务器**：

- 任何人可以连接、可以订阅任意 topic；
- 我们无法保证数据不被第三方读取/伪造；
- 不要用它传真实家庭数据，更不能当作生产方案。

APP 设置页已用黄色警告标注；README 也明确“仅演示”。

### 4.2 生产推荐：自建 broker + TLS + 认证 + 随机 topic

1. **broker**：EMQX 或 Mosquitto，只开 8883（TLS），关闭 1883 明文（或仅内网）。
2. **证书**：Let's Encrypt / 企业 CA；Pi 与 APP 校验服务端证书；**不要** `--insecure`。
3. **认证**：
   - 每个家庭一个账号（用户名 `watchman`，密码/token 随机 ≥16 位）；
   - broker 开 `allow_anonymous false`；
   - APP 设置页填 token（作为密码）；
   - Pi 发布脚本 `--token`。
4. **授权（ACL）**：
   - Pi 账号只允许 `write watchman/<token>/#`；
   - APP 账号只允许 `read watchman/<token>/#`；
   - 禁止 `#` 通配读写、禁止 `$SYS`。
5. **topic 随机化**：`watchman/<32位随机token>/state`，不要把房间名/人名放 topic。
6. **限速/防重放**：broker 侧限连接频率；APP 按 `ts` 丢弃 >10 秒的旧消息（可扩展）。
7. **最小数据**：payload 只有状态/概率，不含图像、音频、身份信息；不要在 topic/ payload
   里放姓名、门牌号。

### 4.3 Mosquitto 最小配置示例

```conf
# /etc/mosquitto/conf.d/watchman.conf
listener 8883
cafile   /etc/mosquitto/certs/ca.crt
certfile /etc/mosquitto/certs/server.crt
keyfile  /etc/mosquitto/certs/server.key
allow_anonymous false
password_file /etc/mosquitto/passwd
acl_file      /etc/mosquitto/acl

# /etc/mosquitto/acl
user watchman-pi
topic write watchman/7f3a9c2e/#
user watchman-app
topic read watchman/7f3a9c2e/#
```

创建账号：

```bash
sudo mosquitto_passwd -c /etc/mosquitto/passwd watchman-pi
sudo mosquitto_passwd    /etc/mosquitto/passwd watchman-app
sudo systemctl restart mosquitto
```

Pi 发布：

```bash
python3 watchman_seed/mqtt_publish_state.py \
  --broker ssl://mqtt.example.com:8883 \
  --topic watchman/7f3a9c2e/state \
  --token '<watchman-pi 密码>'
```

APP：broker 填 `ssl://mqtt.example.com:8883`，topic 填 `watchman/7f3a9c2e/state`，
token 填 `<watchman-app 密码>`。

### 4.4 常见攻击面

| 风险 | 缓解 |
|---|---|
| 公共 broker 被任意订阅 | 生产禁止使用公共 broker |
| topic 可猜 | 32 位随机 token；ACL 限制 |
| 明文 1883 被嗅探 | 只开 8883 TLS；关闭明文 |
| 伪造 Pi 发布假跌倒 | broker 账号隔离 + ACL write 限定；APP 显示 `ts`，异常旧数据丢弃 |
| 手机被恶意 APP 读取 | token 存 SharedPreferences（本版本）；高安全场景用 Android Keystore/加密存储 |
| 断网/重连风暴 | 指数退避重连（mqtt_client autoReconnect），broker 限流 |
| 后台收不到告警 | 本版本无前台服务/推送；需要时接 FCM 或 foreground service（后续工作） |

## 5. 部署/运维检查清单

- [ ] broker 仅 8883，证书有效，`openssl s_client -connect host:8883` 能验链
- [ ] 匿名关闭，Pi/APP 各自独立账号
- [ ] ACL 只允许对应 topic 读写
- [ ] topic 含随机 token，不含个人信息
- [ ] Pi 发布脚本用 systemd 常驻（`Restart=always`），日志进 journald
- [ ] APP 设置页“测试 MQTT 连接”成功；断网 2 次后显示离线灰条
- [ ] 定期轮换 token（APP 与 Pi 同步改）

## 6. 排错

| 现象 | 排查 |
|---|---|
| APP 测试 MQTT 失败 | broker 地址/端口；手机网络是否封 8883；证书是否有效（勿长期 `--insecure`） |
| 连上但收不到 | topic 是否完全一致（大小写/斜杠）；ACL 是否允许 read；Pi 是否在 publish |
| 中文乱码/解析失败 | 发布端必须 UTF-8（paho 默认）；禁止 `addString`（UTF-16） |
| 时断时续 | 手机省电策略杀后台；APP 需保持前台；broker 限流/网络抖动 |
| 数据过期 | payload 的 `ts` 是否是当前；retain 是否开着导致旧消息 |
| 409/证书错误 | 自签证书需在 Android 信任链中，或生产换正规 CA |

## 7. 与 APP 代码的对应关系

- `lib/services/mqtt.dart`：`MqttServerClient.withPort(host, clientId, port)`、`secure=true`、
  `keepAlivePeriod=30`、`autoReconnect=true`、QoS1 订阅；中文 payload 手动按无符号字节
  UTF-8 解码（规避 mqtt_client 的 `bytesToStringAsString` 缺陷）。
- `lib/models/state.dart`：`WatchState.fromJson` 容错（缺 `probs9`/`votes` 也不崩）。
- `tool/mqtt_probe.dart`：开发机 TLS 发布/订阅 + 中文 JSON 解析验证脚本。
