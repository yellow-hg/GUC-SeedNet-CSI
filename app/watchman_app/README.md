# 守望 · Android APP（Flutter）

原生 Android 客户端，替代/补充网页 PWA；保留 `app/` 下的网页看板用于调试。

- **包名**：`com.watchman.app`
- **APK**：`build/app/outputs/flutter-apk/app-release.apk`（约 48.9 MB）
- **界面**：深色、中文、横竖屏自适应
- **数据源**：局域网 REST（同网调试）或 MQTT over TLS（跨网络）

## 1. 功能

| 页面 | 内容 |
|---|---|
| 首页 | 超大状态字（9 类各一色）、置信度、有人/无人、更新时间；9 类概率条（可折叠）；三模型 votes 徽标；跌倒三态 NONE/WATCH/CONFIRMED；CONFIRMED 全屏红 + 震动 + 声音（可点“我知道了”关闭本次全屏） |
| 历史 | 最近 100 条判定（时间/类别/置信），跌倒红色高亮，可清空 |
| 设置 | 数据源（REST / MQTT）、服务器地址、broker/topic/token、测试连接、恢复默认 |
| 离线兜底 | 连续 2 次失败显示“设备离线”灰条，保留最后画面，不白屏 |

## 2. 构建

环境（本仓库已验证）：

- Flutter 3.44.5 stable（Dart 3.12.2）
- Android SDK（`ANDROID_HOME` 指向 SDK；build-tools 37 / platform 36）
- JDK（本机用 Android Studio 自带 JBR 21；`flutter doctor` 显示的 Java 即可）

```bash
cd app/watchman_app

# 依赖（已 pub add：http / mqtt_client / shared_preferences）
flutter pub get

# 静态检查（应无 issue；tool/ 是开发脚本，已 exclude）
flutter analyze

# 构建 release APK
flutter build apk --release
```

产物：

```
app/watchman_app/build/app/outputs/flutter-apk/app-release.apk
```

> 说明：模板默认用 debug keystore 签 release（仅演示/内测）。正式上架需要
> 自己生成 keystore 并在 `android/app/build.gradle.kts` 配置 `signingConfigs`。

### 本次构建记录

- 命令：`flutter build apk --release`
- 结果：**成功**，`app-release.apk` = 51,265,576 字节（约 48.9 MB）
- SHA-256：`BCF33899B9FFB9136F03C495398091623ACE35F23816BFB2A8C58FD8A8C9FB54`
- 包信息（`aapt2 dump badging`）：`package com.watchman.app`、label `守望`、
  `minSdk 24`、`targetSdk 36`、权限 INTERNET/ACCESS_NETWORK_STATE/VIBRATE/WAKE_LOCK
- 构建期修复：Kotlin 增量缓存报错 → `android/gradle.properties` 加
  `kotlin.incremental=false` 后通过

## 3. 配置服务器

打开 APP → 设置：

### 局域网 REST（同 Wi-Fi）

- 地址：`http://<Pi-IP>:8321` 或 `http://watchman.local:8321`
- 每秒轮询 `GET /api/state`
- 手机与 Pi 必须在同一 Wi-Fi（或 Pi 热点）

> Android 9+ 默认禁止明文 HTTP；本项目 `AndroidManifest.xml` 已设
> `usesCleartextTraffic="true"`（仅用于局域网部署）。

### MQTT 跨网络（推荐给子女远程看）

- Broker：`ssl://broker.emqx.io:8883`
- Topic：`watchman/<deviceId>/state`（与 Pi 发布一致）
- Token：公共 broker 留空；私有 broker 填密码（用户名固定 `watchman`）
- APP 使用 `mqtt_client`：TLS、QoS 1、心跳 30s、断线自动重连
- 消息 payload = `/api/state` 同构 JSON

**⚠ 公共 broker 仅用于演示**：broker.emqx.io 是公开测试服务器，任何知道 topic
的人都能订阅；生产必须自建 Mosquitto/EMQX + TLS + 认证 + 随机 topic token。

## 4. Pi 端发布 MQTT

Pi 仓库自带 `watchman_seed/mqtt_publish_state.py`：

```bash
# 公共 broker（仅测试）
python3 watchman_seed/mqtt_publish_state.py \
    --broker ssl://broker.emqx.io:8883 \
    --topic watchman/demo/state

# 自建 broker（推荐）
python3 watchman_seed/mqtt_publish_state.py \
    --broker ssl://mqtt.example.com:8883 \
    --topic watchman/home-01/<随机token>/state \
    --token '<broker密码>'
```

它每秒读取 `http://127.0.0.1:8321/api/state`（或 `--state-file` 指定
`live_state.json`）并发布，QoS 1、自动重连。生产建议做成 systemd 服务常驻。

## 5. 演示步骤

1. **同网演示（REST）**
   - Pi 启动 `watchman-api`（8321），手机连同一 Wi-Fi
   - APP 设置选“局域网 REST”，填 `http://<Pi-IP>:8321`，点“测试 REST 连接”
   - 首页应 1 秒内显示状态；断网 2 秒后出现灰色“设备离线”，画面保留
2. **跨网演示（MQTT）**
   - Pi 运行 `mqtt_publish_state.py --broker ssl://broker.emqx.io:8883 --topic watchman/demo/state`
   - 手机（用 4G/其他 Wi-Fi）APP 设置选“MQTT”，填同样的 broker/topic，点“测试 MQTT 连接”
   - 首页显示来自 Pi 的 9 类概率与跌倒状态
3. **验证 MQTT 链路（开发机）**

```bash
cd app/watchman_app
dart run tool/mqtt_probe.dart
```

最近一次实测输出（2026-11-19）：

```
[probe] TCP/TLS 已连接 broker.emqx.io:8883
[probe] SUBACK 已收到
[probe] 收到并解析成功：activity=行走 conf=81.2% probs9=9 votes=3 fall=NONE route=ensemble3
[probe] PASS：MQTT over TLS + 9 类 JSON 解析链路可用
```

> 该测试证明「TLS 连接 + 发布/订阅 + 中文 UTF-8 JSON + App 解析」在开发机网络可用；
> 手机侧需在设置页点“测试 MQTT 连接”再确认一次（不同运营商网络策略可能不同）。

## 6. 工程结构

```
lib/
  main.dart                 # AppController：设置/历史/离线/数据源切换
  theme.dart                # 深色主题 + 9 类配色
  models/state.dart         # WatchState / HistoryItem / JSON 解析
  services/api.dart         # 局域网 REST（超时/友好错误）
  services/mqtt.dart        # MQTT over TLS（QoS1/心跳/自动重连）
  pages/home.dart           # 大状态 + 概率条 + 跌倒全屏 + 震动/声音
  pages/history.dart        # 最近 100 条
  pages/settings.dart       # 数据源/服务器/MQTT/测试连接
tool/mqtt_probe.dart        # 开发机 MQTT 验证脚本（不打包）
android/                    # 包名 com.watchman.app；明文 HTTP 开关；权限
```

## 7. 已知限制

- **仅前台运行**：没有做 Android 前台服务/推送；APP 退到后台后 MQTT/REST 可能被系统挂起，
  不会在后台弹告警。需要后台告警时应加 foreground service 或接入 FCM/厂商推送（后续工作）。
- **无定位/相机/麦克风权限**：只收状态 JSON，不采集图像音频。
- **未在真机安装验证**：本机 `adb devices` 无 Android 设备/模拟器，只验证了 APK 构建与
  MQTT 链路；首次安装请允许“未知来源安装”。
- **公共 broker 不安全**：只用于演示；生产必须自建 broker（见 `docs/APP-MQTT.md`）。
- **签名**：release APK 用 debug 签名，不能用于应用商店；正式发布请换正式 keystore。
