# 守望 · 有人/无人 语音播报（电脑版）

只做一件事：**检测到有人 → 说"你好"；人走了 → 说"再见"。**

语音用 Windows 自带 SAPI（`Microsoft Huihui Desktop`，zh-CN），**不需要装任何东西**。

---

## 快速开始

| 想做什么 | 双击 |
|---|---|
| 立刻听效果（自动循环演示） | `启动演示.bat` |
| 手动按 1/0 触发 | `启动手动.bat` |

演示时会同时开一个状态页：<http://127.0.0.1:8322/>
同网手机也能看：`http://<本机IP>:8322/`（大字号显示 有人 / 无人）

---

## 四种状态来源

```bat
:: ① 自动演示（无人 6s → 有人 6s 循环）
python presence_announce_pc.py --source demo --demo-dwell 6 --serve 8322

:: ② 手动键盘：1=有人  0=无人  q=退出
python presence_announce_pc.py --source keys --serve 8322

:: ③ 读接口（接树莓派 / 本机看板，本阶段接真实设备就用这个）
python presence_announce_pc.py --source http --url http://192.168.43.51:8321/api/state

:: ④ 读文件（脚本注入状态，做自动化测试）
python presence_announce_pc.py --source file --path _state.json
```

`_state.json` 内容：`{"presence": true}` 或 `{"presence": false}`

---

## 关键参数

| 参数 | 默认 | 作用 |
|---|---|---|
| `--stable` | 1.5 | 状态要**连续保持**多久才算变化（秒）。调大更稳、调小更灵敏 |
| `--cooldown` | 5 | 两次播报最小间隔（秒），防止边界抖动反复喊 |
| `--hello` / `--bye` | 你好 / 再见 | 想换话就改这里 |
| `--voice` | 自动选中文 | 语音名，`Microsoft Huihui Desktop` |
| `--rate` | 0 | 语速 -10~10 |
| `--quiet` | 关 | 只打印日志不发声（自测用） |
| `--serve` | 0 | 开状态页的端口，0=不开 |

---

## 已验证的运行记录

```
19:10:43  初始状态 = 无人（不播报）
19:10:47  有人 → 说 '你好'  (成功)
19:10:51  无人 → 说 '再见'  (成功)
19:10:55  有人 → 说 '你好'  (成功)
```

---

## 下一步：接真实设备

数据链路是现成的：

```
ESP32(CSI) → 串口 → serial_live.py(推理) → live_state.json → /api/state
                                                                    ↑
                                            本脚本 --source http 读这里
```

**做法**：先按原流程启动 `serial_live.py` + `seed_api.py`（8321），然后把本脚本切成
`--source http --url http://<设备IP>:8321/api/state`，其它逻辑一行不用改。

到树莓派上部署时，用同一套逻辑的 Linux 版：`deploy/raspi/presence/announce_presence.py`
（TTS 换成 espeak-ng，音频走 HDMI / USB 音箱）。

---

## 常见问题

**听不到声音**
1. 确认系统音量与输出设备（右下角扬声器图标）
2. 先用这条命令单独验证 SAPI：
   ```powershell
   powershell -NoProfile -Command "Add-Type -AssemblyName System.Speech; (New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak('测试')"
   ```

**中文读成英文腔**
说明没选到中文语音。查已安装语音：
```powershell
powershell -NoProfile -Command "Add-Type -AssemblyName System.Speech; (New-Object System.Speech.Synthesis.SpeechSynthesizer).GetInstalledVoices() | %{ $_.VoiceInfo.Name + ' | ' + $_.VoiceInfo.Culture }"
```
没有 `zh-CN` 就到「设置 → 时间和语言 → 语音」里添加中文语音包。

**一有人就狂喊**
把 `--stable` 调到 2.5~3，`--cooldown` 调到 10。
