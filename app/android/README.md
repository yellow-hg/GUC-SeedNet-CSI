# 守望 · Android WebView 壳（可选）

> 只有在"必须发 APK"（客户要求、比赛演示需要安装包、或要上架）时才用。
> 日常给家属用，**优先用 PWA「添加到主屏幕」**——一套代码 iOS/Android 通吃，还带离线缓存。

## 它是什么

一个最小 Android 工程：启动后全屏加载守望 PWA 的地址（`index.html`），
开启 JS / DOM Storage / 明文 HTTP（内网调试用），返回键走网页历史。

## 怎么改地址

默认 `http://192.168.1.10:8080/index.html`。三种改法：

1. 命令行构建时传参：
```bash
./gradlew assembleDebug -PwatchmanAppUrl="http://192.168.1.10:8080/index.html"
```
2. 改 `app/build.gradle.kts` 里 `defaultConfig` 的 `watchmanAppUrl` 默认值。
3. 首次启动后（未实现设置页）——建议直接用方法 1/2，把地址固化成"这一批设备专用"。

## 构建

```bash
# 需要 JDK 17 + Android SDK（compileSdk 34）
cd app/android
./gradlew assembleDebug
# 产物：app/build/outputs/apk/debug/app-debug.apk
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

## 重要限制（如实说明）

1. **纯 WebView 壳没有离线缓存**：浏览器只在 HTTPS/localhost 下允许注册 Service Worker；
   WebView 里以 `http://` 加载时 SW 不生效，断网会显示"设备离线"页面但不会真正缓存。
   要离线能力，请用 PWA 安装，或给 WebView 加 HTTPS + `ServiceWorkerClient` 拦截（工作量大，二期）。
2. **明文 HTTP**：`usesCleartextTraffic="true"` 只建议内网演示；对外发布必须 HTTPS。
3. **推送**：WebView 壳里 Web Push 不可用；告警推送请走 PWA + `push.md` 的通道（微信/短信）。
4. **图标**：当前用系统默认图标；要换成品牌图标，把 `icons/icon-512.png` 放到
   `app/src/main/res/mipmap-*/ic_launcher.png` 并在 manifest 里引用。

## 文件

```
android/
├── README.md
├── settings.gradle.kts
├── build.gradle.kts
├── gradle.properties
└── app/
    ├── build.gradle.kts
    └── src/main/
        ├── AndroidManifest.xml
        └── java/com/watchman/app/MainActivity.java
```

*Android 壳 · v1.0 · 2026-11-19*
