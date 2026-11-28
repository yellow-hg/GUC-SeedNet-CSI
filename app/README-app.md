# 守望 · 家属端 APP（PWA）

> ⚠️ **本目录首页是旧版（9 类动作概率条），产品版家属端在 [`app/life/`](./life/index.html)。**
>
> - 新版：`app/life/` —— 只显示「有人/无人 + 今日判断 + 作息 + 每日报告 + 一键确认」，
>   数据来自 `python -m watchman_life export`（本地离线生成）。
> - 起法：`python -m watchman_life serve --port 8791` → http://127.0.0.1:8791/
> - 旧版保留，用于工程联调与演示 9 类模型输出。

> 给家属/护工用的手机页面：打开就能看到老人现在的状态、收到跌倒提醒。
> 形态：**可安装的网页应用（PWA）**，一套代码 iOS/Android 都能用，不依赖应用商店。
> 可选：`android/` 下有一个 WebView 壳工程，需要 APK 时再用。

---

## 1. 它长什么样

| 页面 | 内容 |
|---|---|
| `index.html`（首页） | 老人称呼/房间 + 状态色块（绿=正常、黄=注意、红=跌倒）+ 大字状态（9 类全显示）+「置信 94.6% · 一致度 3/3 · 更新于 2 秒前」+ 9 类概率条（默认前 3 名，可展开全部）+ 三个大按钮 |
| `history.html`（记录） | 今天的事件时间线（读 `/chain/tail`），跌倒事件红色标注，可「只看告警」 |
| `settings.html`（设置） | 服务器地址（可填 IP）、告警声音、刷新间隔、夜间模式、护工电话、安装指引 |

**面向家属，不面向工程师**：页面上不出现 CSI、probs9、embedding、fall_state 这类词；网络失败只说"设备离线 / 暂时读不到记录"，不弹 JSON、不显示报错堆栈。

---

## 2. 文件清单

```
app/
├── index.html                  首页（家人视角）
├── history.html                今天的事件时间线
├── settings.html               设置 + 安装指引
├── common.css                  公共样式（深色优先，支持系统浅色）
├── common.js                   公共逻辑（设置/接口/状态判定/格式化）
├── manifest.webmanifest        PWA 清单（name=守望, display=standalone, 深色主题）
├── service-worker.js           离线壳 + 接口 network-first（5 秒超时回退缓存）+ Web Push
├── push.md                     微信/短信/Web Push 方案与接口
├── README-app.md               本文件
├── icons/
│   ├── icon.svg                设计源
│   ├── icon-192.png            192×192（manifest）
│   ├── icon-512.png            512×512（manifest / 启动图）
│   ├── icon-maskable-512.png   512×512（Android 自适应图标）
│   ├── apple-touch-icon-180.png 180×180（iOS 主屏幕）
│   └── favicon-32.png
├── tools/make_icons.py         重新生成图标（Pillow，几何与 icon.svg 一致）
└── android/                    可选：WebView 壳工程（需要 APK 时）
```

**体积**（实测）：
- 首页首屏三件套 `index.html + common.css + common.js` = **30.1 KB**（< 200 KB 要求）
- PWA 壳（三个页面 + 样式/脚本 + manifest + service worker + 5 个图标）= **约 139 KB**
- 微信小程序（`miniprogram/`，含提示音）= **约 74 KB**
- 无外部 CDN、无外部字体、无第三方脚本；4G 下首屏 < 2 秒。

> 微信小程序版见 [`miniprogram/README-miniprogram.md`](./miniprogram/README-miniprogram.md)（同一后端，两种壳）。

---

## 3. 本地跑起来（3 步）

### 第 1 步：启动守望服务（API）
```powershell
cd <repo>\watchman_seed
<repo>\.venv-gpu\Scripts\python.exe -m uvicorn seed_api:app --host 0.0.0.0 --port 8321
```
看到 `Uvicorn running on http://0.0.0.0:8321` 即成功。浏览器打开 http://127.0.0.1:8321/health 应返回 `{"status":"ok",...}`。

### 第 2 步：启动 APP 静态页
```powershell
cd <repo>\app
python -m http.server 8080
```

### 第 3 步：打开
浏览器访问 **http://127.0.0.1:8080/**，应看到首页，并在几秒内显示真实状态（9 类）。

> 也可以用任意静态服务器（nginx、`npx serve`、树莓派上的 `http.server`），只要把 `app/` 目录作为根。

---

## 4. 怎么连到服务器

优先级从高到低：

1. **地址栏参数**：`http://127.0.0.1:8080/?api=http://192.168.1.10:8321`
2. **设置页保存的地址**（`localStorage`，键 `watchman.pwa.v1`）
3. 如果 APP 就挂在 8321 端口（与 API 同源），自动用同源
4. 默认：`http://127.0.0.1:8321`

**手机访问**：手机和电脑连同一个 Wi-Fi，把 `127.0.0.1` 换成电脑的**局域网 IP**（`ipconfig` 查看），例如：
- APP：`http://192.168.1.10:8080/`
- API：设置页填 `http://192.168.1.10:8321`

> 跨端口访问需要 API 开启 CORS。本项目已在 `seed_api.py` 加了 `CORSMiddleware`（默认 `*`，可用环境变量 `WATCHMAN_CORS_ORIGINS` 收紧）。**改动后需重启 uvicorn 才生效。**

---

## 5. 安装到手机主屏幕

### iPhone / iPad（Safari，3 步）
1. 用 **Safari** 打开 `http://<电脑IP>:8080/`（不要用微信内置浏览器）。
2. 点屏幕底部中间的 **分享** 按钮（方框 + 向上箭头）。
3. 在菜单里往下滑，点 **「添加到主屏幕」** → 右上角「添加」。
   - 桌面会出现「守望」图标；点开是全屏、无浏览器地址栏。

### 安卓（Chrome / Edge，3 步）
1. 用 **Chrome** 打开 `http://<电脑IP>:8080/`。
2. 点右上角 **三个点** 菜单。
3. 点 **「添加到主屏幕」** 或 **「安装应用」** → 确认。
   - 若菜单里没有"安装"，说明当前不是 HTTPS/localhost，浏览器不认为它是可安装应用；可先用普通书签，或按第 6 节配 HTTPS。

> 微信里打开时，右上角「…」→「在浏览器打开」，再按上面步骤安装。

---

## 6. 离线与弱网

- `service-worker.js` 会缓存壳资源（首页/记录/设置/样式/脚本/图标）。
- **断网/服务器挂了**：页面仍能打开，顶部出现灰色「设备离线」条，大字显示"设备离线"，下方保留最后一次已知状态，并每 3 秒自动重试；不会白屏、不会弹报错。
- `/api/state` 与 `/chain/tail` 走 **network-first + 5 秒超时回退缓存**；完全没缓存时返回合成 JSON（`_offline:true`），页面照样走"设备离线"分支。
- Service Worker 只在 **HTTPS 或 localhost** 下注册；局域网 `http://192.168.x.x` 打开时页面可用，但**离线缓存不生效**（浏览器安全限制），需要离线能力请配 HTTPS。

---

## 7. 图标与清单

- 图标设计源 `icons/icon.svg`；PNG 由 `tools/make_icons.py` 生成（本机无 SVG 光栅化器，脚本用 Pillow 按同一套几何参数绘制）：
```powershell
python app\tools\make_icons.py
```
- `manifest.webmanifest` 是合法 JSON，可直接 `python -m json.tool` 校验。
- `display: standalone`、`theme_color/background_color = #0b1220`（深色）、`orientation: portrait`、含 192/512/maskable 三个图标与两个快捷方式（记录/设置）。

---

## 8. 常见问题

| 现象 | 排查 |
|---|---|
| 首页一直"正在连接"/显示"设备离线" | ① API 是否启动（访问 `/health`）；② 设置页地址是否带 `http://` 和端口；③ 手机与电脑是否同一 Wi-Fi；④ 电脑防火墙是否放行 8321/8080 |
| 设置页"测试连接"失败 | 同上；另外跨端口需要 CORS，确认 API 是**重启后**的版本 |
| 微信里打不开/不能安装 | 用「在浏览器打开」；微信内置浏览器不支持添加到主屏幕 |
| 安装后打开是白屏 | 先确认浏览器直接访问正常；iOS 需 Safari 安装；检查是否被"限制网站"策略禁用 |
| 通知不响 | 浏览器要求先有用户交互；点一下页面任意按钮后再试；iOS 需先安装到主屏幕 |
| 声音开关无效 | 静音键/专注模式；部分浏览器禁止自动播放，需一次点击授权 |

---

## 9. 可选：WebView 壳（APK）

见 `app/android/README.md`。只有在"必须发 APK 给客户/上架"时才需要；日常使用 PWA 足够。

---

*README-app.md · v1.0 · 2026-11-19 · 配套 API：`watchman_seed/seed_api.py`（`/api/state`、`/chain/tail`、`/alert/ack`）*
