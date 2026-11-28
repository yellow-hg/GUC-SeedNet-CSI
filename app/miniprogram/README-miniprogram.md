# 守望 · 微信小程序（家属端）

> 原生小程序工程（不用 uni-app，无构建链），三个页面：首页 / 记录 / 设置。
> 与 PWA 共用同一个后端（`watchman_seed/seed_api.py` 的 `/api/state`、`/chain/tail`、`/alert/ack`）。
> 页面面向家属：不出现 CSI、probs9、embedding 等术语；请求失败只说"设备离线 / 暂时读不到记录"。

---

## 1. 文件清单

```
app/miniprogram/
├── app.json                    页面注册 + 深色 window + tabBar
├── app.js                      全局入口（写默认服务器地址）
├── app.wxss                    全局深色样式
├── project.config.json         工程配置（appid 待替换；urlCheck=false）
├── sitemap.json
├── utils/api.js                请求封装：3 秒超时、失败重试 1 次、永不抛异常
├── assets/alert.wav            跌倒提示音（0.7 秒，双音）
├── pages/index/                首页：9 类大字 + 置信/一致度/秒前 + 三模型投票 + 概率条
├── pages/history/              记录：今天的时间线，跌倒红色
└── pages/settings/             设置：服务器地址、告警声音、刷新间隔、真机须知
```

配套：`app/deploy/Caddyfile`（树莓派 HTTPS / 反代示例）。

---

## 2. 五步跑起来（开发者工具）

### 第 1 步：注册小程序
1. 打开 https://mp.weixin.qq.com → 立即注册 → 选「小程序」。
2. 个人主体即可开发调试；**发布**需要完成主体认证（个人/企业按平台要求）。
3. 注册完成后，在「开发管理 → 开发设置」里能看到 **AppID**。

### 第 2 步：下载微信开发者工具
https://developers.weixin.qq.com/miniprogram/dev/devtools/download.html
选「稳定版」，安装后微信扫码登录。

### 第 3 步：导入工程
1. 开发者工具 → 导入项目 → 目录选 `<repo>\app\miniprogram`。
2. AppID 填你自己的（或先选「测试号」）。
3. 也可以直接改 `project.config.json` 里的 `"appid": "touristappid"` 为你的 AppID。

### 第 4 步：勾选「不校验合法域名」（局域网调试必须）
开发者工具右上角 **详情** → **本地设置** → 勾选：

> ☑ 不校验合法域名、web-view（业务域名）、TLS 版本以及 HTTPS 证书

工程里 `project.config.json` 已设 `"urlCheck": false`，导入后通常已是勾选状态；**换电脑/换工具版本时要再确认一次**。

### 第 5 步：改服务器地址 + 真机预览
1. 小程序里进「设置」→ 服务器地址：默认 `http://192.168.4.1:8321`（树莓派热点默认网关）。
   - 树莓派用家里 Wi-Fi（STA 模式）时，填路由器给树莓派分配的 IP，例如 `http://192.168.1.10:8321`。
2. 点「测试连接」，看到「连接成功」。
3. 开发者工具右上「预览」→ 手机扫码；**预览时勾选「打开调试」**。
4. 首页应在 1 秒内出现状态（默认每 1 秒轮询一次，可在设置里改成 2/3/5 秒）。

> 树莓派上先启动 API：
> ```bash
> cd ~/watchman/watchman_seed
> python3 -m uvicorn seed_api:app --host 0.0.0.0 --port 8321
> ```
> 手机浏览器先访问 `http://<树莓派IP>:8321/health`，能看到 `{"status":"ok"}` 再进小程序。

---

## 3. 硬约束（小程序特有，必须知道）

| # | 约束 | 说明 |
|---|---|---|
| 1 | **正式版必须 HTTPS** | `wx.request` 只允许 https（开发工具勾选"不校验"后可临时放行 http） |
| 2 | **域名必须已 ICP 备案** | 微信要求 request 合法域名是已备案域名 |
| 3 | **不能用 IP、不能带端口** | 正式环境的 request 域名只能是 `https://app.example.com`（443），不能是 `http://192.168.4.1:8321` |
| 4 | **必须在小程序后台登记** | 微信公众平台 → 开发 → 开发管理 → 开发设置 → **服务器域名** → request 合法域名；有修改次数限制（以平台当前规则为准） |
| 5 | **局域网调试必须勾「不校验合法域名」** | 否则报 `request:fail url not in domain list` |
| 6 | **降低域名/发布门槛** | 个人主体也能发布，但类目与能力受限；涉及健康监测类目需按平台要求提交资质（以微信审核为准） |

> 结论：**局域网演示**用「不校验」+ HTTP 直连；**对外发布**必须有备案域名 + 受信任 HTTPS 证书 + 后台登记。

---

## 4. 树莓派 HTTPS 三种方案

### 方案 A：调试直连 HTTP（最快，仅演示）
- 树莓派：`uvicorn seed_api:app --host 0.0.0.0 --port 8321`
- 小程序：设置里填 `http://192.168.4.1:8321`
- 开发者工具：勾「不校验合法域名」
- 适用：比赛演示、宿舍联调。**不能发布**，真机偶发被拦截时改用「真机调试」。

### 方案 B：Caddy 自签证书（局域网 HTTPS，仅开发）
```bash
sudo apt install caddy
sudo cp ~/watchman/app/deploy/Caddyfile /etc/caddy/Caddyfile
sudo systemctl reload caddy
```
`Caddyfile` 已写好（见 `app/deploy/Caddyfile`）：
- `192.168.4.1:8443` + `tls internal`（自签 CA）
- 静态页 `root * /home/pi/watchman/app`
- `/api/*`、`/chain/*`、`/alert/*`、`/health` 反代到 `127.0.0.1:8321`

然后：
- 小程序设置里填 `https://192.168.4.1:8443`
- 开发者工具仍需勾「不校验…HTTPS 证书」（自签不被信任）
- 浏览器访问需先信任自签证书（首次会警告）

> ⚠️ 自签证书**不能用于正式发布**：微信正式版只信任受信任 CA 签发的证书。

### 方案 C：反向代理到云端已备案域名（商用）
```
树莓派(8321) → frp / ssh -R / WireGuard → 云服务器(nginx/caddy, 443) → https://app.example.com
```
- 云服务器装 Caddy/nginx，用 Let's Encrypt 或云厂商免费证书；
- 反代 `/api/*`、`/chain/*`、`/alert/*`、`/health` 到隧道出口；
- 小程序后台登记 `https://app.example.com`；
- 这是唯一能"正式发布 + 真机随时访问"的方案。

Caddy 正式站点示例（已注释在 `app/deploy/Caddyfile` 里）：
```
app.example.com {
    tls you@example.com
    root * /home/pi/watchman/app
    file_server
    reverse_proxy /api/*   127.0.0.1:8321
    reverse_proxy /chain/* 127.0.0.1:8321
    reverse_proxy /alert/* 127.0.0.1:8321
    reverse_proxy /health  127.0.0.1:8321
}
```

---

## 5. 小程序后台「服务器域名」登记步骤

1. 登录 https://mp.weixin.qq.com
2. 左侧 **开发** → **开发管理** → **开发设置**
3. 找到 **服务器域名** → 点「修改」
4. **request 合法域名** 填：`https://app.example.com`（不要带端口、不要带路径）
5. 保存（可能需要管理员扫码确认）
6. 开发者工具 → 详情 → 域名信息，确认已同步

> 开发/体验阶段也可以不登记，靠「不校验合法域名」；但**提交审核前必须登记**，否则线上请求全部失败。

---

## 6. 页面与数据说明

| 页面 | 数据来源 | 刷新 |
|---|---|---|
| 首页 | `GET /api/state` | 默认每 1 秒（可在设置改 2/3/5 秒） |
| 记录 | `GET /chain/tail?n=500` | 每 15 秒 + 手动刷新 |
| 设置 | 本地 `wx.setStorageSync('watchman_mp')` | 保存后回首页自动生效 |

首页展示：
- 大字状态：**无人 / 坐着 / 行走 / 跑步 / 转身 / 跳跃 / 挥手 / 蹲下 / 跌倒**（9 类，与看板一致）；
- 一行：`置信 94.6% · 一致度 3/3 · 2 秒前`；
- 三模型投票（`votes` 数组，映射为"模型一/二/三"，不暴露内部模型名）；
- `probs9` 横向条：默认前 3 名，点「展开全部 9 类」显示全部 9 条（纯 view 宽度百分比，不用 canvas）；
- 断网：顶部灰条「设备离线」+ `wx.showToast`，保留最后已知状态并自动重试。

**隐私**：小程序只读状态，不上传任何数据；不采集图像；服务器地址仅存本机 storage。

---

## 7. 常见报错对照

| 报错 | 原因 | 处理 |
|---|---|---|
| `request:fail url not in domain list` | 没勾「不校验合法域名」或后台未登记 | 开发工具勾选；正式版去后台登记 |
| `request:fail ssl handshake error` | 自签证书 | 开发用「不校验」；正式换受信任证书 |
| `request:fail timeout` | IP/端口错、不在同一网络、防火墙 | 浏览器先访问 `/health`；检查树莓派 `ufw`/路由器 AP 隔离 |
| 首页一直"设备离线" | API 没启动 / 地址填错 | 设置页「测试连接」 |
| 真机预览正常、体验版失败 | 体验版可能不走「不校验」 | 用「真机调试」，或先按方案 C 配 HTTPS |
| 声音不响 | 手机静音 / 音频未加载 | 检查设置页开关；`assets/alert.wav` 是否随包上传 |

---

## 8. 与 PWA 的关系

| | PWA（`app/` 根目录） | 小程序（`app/miniprogram/`） |
|---|---|---|
| 安装 | 浏览器「添加到主屏幕」 | 微信里打开/扫码 |
| 发布门槛 | 低（HTTPS 即可） | 高（备案域名 + 后台登记 + 审核） |
| 离线 | Service Worker 缓存 | 无（可加本地缓存，但不做） |
| 适用 | 家属日常、机构演示 | 微信生态传播、老人家属已有微信 |

**共用后端**：两边都只读 `/api/state` 与 `/chain/tail`，写 `/alert/ack`；改后端不影响两边。

---

*README-miniprogram.md · v1.0 · 2026-11-19 · 配套后端 `watchman_seed/seed_api.py`*
