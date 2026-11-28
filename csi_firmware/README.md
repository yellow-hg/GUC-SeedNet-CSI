# WiFi CSI 双板采集固件（ESP-IDF 5.5.x / ESP32-S3）

自行编写的 CSI 采集固件，不依赖 ESP32-CSI-Tool，适配 **ESP-IDF v5.5.6**。

**当前状态：已跑通，实测 51—55 Hz 连续数据流，CSV/画图管线可用。**

---

## 架构（V2）

```
┌──────────────────────┐                 ┌──────────────────────┐
│  RX 板 = AP          │   WiFi 2.4G     │  TX 板 = STA         │
│  SSID: CSI_AP        │ ◄────────────── │  连接 CSI_AP         │
│  IP: 192.168.4.1     │   单播 UDP      │  每 5ms 发 64 字节   │
│  采集 CSI → UART     │   200 包/秒     │  到 192.168.4.1:12345│
└──────────┬───────────┘                 └──────────────────────┘
           │ USB 串口 921600
           ▼
      电脑 Python 解析
```

### 为什么是这个架构

V1 曾让 **TX 做 AP、RX 做 STA**，结果 RX 虽然能连上并拿到 IP，但
**25 秒只收到 2 帧**——ESP32 的 SoftAP 转发"自己协议栈发出的广播包"极不可靠。

V2 改成 **RX 做 AP、TX 做 STA 单播到网关**：网关就是 RX 本身，
单播必定送达，从根上绕开广播问题。改完立刻就跑通了。

---

## 目录结构

```
csi_firmware/
├── README.md
├── csi_rx/                 # 烧到接电脑的那块（AP + 采集）
│   ├── CMakeLists.txt
│   ├── sdkconfig.defaults
│   └── main/
│       ├── CMakeLists.txt
│       └── main.c
├── csi_tx/                 # 烧到另一块（STA + 发包）
│   ├── CMakeLists.txt
│   ├── sdkconfig.defaults
│   └── main/
│       ├── CMakeLists.txt
│       └── main.c
└── tools/
    ├── receive.py          # 接收并存 CSV
    ├── plot_csi.py         # 画热力图
    ├── watch.py            # 纯监听，排查用
    ├── list_ports.py       # 列串口
    ├── diag_ports.py       # 双端口诊断
    ├── diag_reset.py       # DTR/RTS 时序穷举
    ├── flash_v2.py         # 一键烧两块板 + 测量
    └── requirements.txt
```

---

## 编译烧录

### 前置条件（会踩的三个坑）

**坑 1：target 必须是 esp32s3**

ESP-IDF 默认 target 是 `esp32`。删过 `sdkconfig` 后 target 会回到默认值，
烧录时报 `This chip is ESP32-S3, not ESP32. Wrong --chip argument?`

```powershell
idf.py set-target esp32s3
```

**坑 2：CSI 默认是关闭的**

`CONFIG_ESP_WIFI_CSI_ENABLED` 在 Kconfig 里是 `default n`。
不开启的话 `esp_wifi_set_csi_config()` 返回 `ESP_FAIL (0xffffffff)`。

本工程 `csi_rx/sdkconfig.defaults` 已预置 `CONFIG_ESP_WIFI_CSI_ENABLED=y`，
但 **`sdkconfig.defaults` 只在 `sdkconfig` 不存在时生效**。

验证：

```powershell
Select-String -Path sdkconfig -Pattern "CONFIG_IDF_TARGET|CSI_ENABLED"
```

必须两行都在：

```
CONFIG_IDF_TARGET="esp32s3"
CONFIG_ESP_WIFI_CSI_ENABLED=y
```

**坑 3：CSI 配置必须在 `esp_wifi_start()` 之后**

放在前面会返回 `ESP_ERR_WIFI_NOT_STARTED (0x3002)`。

---

### 编译

```powershell
cd <repo>\csi_firmware\csi_rx
idf.py set-target esp32s3     # 首次或删过 sdkconfig 时
idf.py build

cd ..\csi_tx
idf.py set-target esp32s3
idf.py build
```

### 烧录

```powershell
idf.py -p COM12 -b 115200 flash    # RX 板（AP + 采集）
idf.py -p COM9  -b 115200 flash    # TX 板（STA + 发包）
```

> COM 口号**每次插拔都会变**，烧之前先查：
> `[System.IO.Ports.SerialPort]::GetPortNames()`

---

## 输出格式（RX 板，UART0 @ 921600）

| 行 | 含义 | 示例 |
|---|---|---|
| `BOOT` | 启动 | `BOOT,csi_rx_v2` |
| `AP_READY` | 热点已开 | `AP_READY,192.168.4.1,ch=6` |
| `CSI_ON` | CSI 已开启 | `CSI_ON` |
| `STA_JOIN` / `STA_LEAVE` | TX 加入/离开 | `STA_JOIN` |
| `CSI` | 一帧数据 | `CSI,-5,384,0000...` |
| `STAT` | 每 10 秒状态 | `STAT,625,51.3,-5,384,1` |
| `ERROR` | 错误码 | `ERROR,csi_config_0xffffffff` |

**CSI 行**：`CSI,<rssi>,<len>,<hex>`
- `len` 常见 128（64 子载波）或 **384（192 子载波，HT40）**
- 每 2 字节一个子载波（imag, real）

**STAT 行**：`STAT,<累计帧>,<实测速率>,<rssi>,<len>,<sta数量>`
- 最后一位 `sta_num = 1` 表示 TX 已连上

---

## 电脑端使用

```powershell
cd <repo>\csi_firmware\tools
pip install -r requirements.txt

# 采数据
python receive.py --port COM12 --seconds 30 --out raw\empty.csv

# 画图
python plot_csi.py raw\empty.csv --save raw\empty.png
```

或者双击 `2-采集数据.bat`（交互式）。

---

## ⚠️ 三个必须知道的运行期坑

### 坑 A：pyserial 的 DTR/RTS 顺序会把板子打进下载模式

打开串口后必须**先 `setRTS(False)`，再 `setDTR(False)`**：

```python
ser = serial.Serial(port, baud)
ser.setRTS(False)   # ★ 必须先：把 IO0 抬高（正常启动模式）
ser.setDTR(False)   # ★ 后：释放 EN（复位）
```

**反过来的话**：DTR 先释放 → EN 抬高时 IO0 还是低 → **板子进入下载模式**，
表现为"串口能打开但一个字节都收不到"。

### 坑 B：monitor 和 Python 不能同时开

串口是独占资源。`idf.py monitor` 开着时 `receive.py` 会报
`PermissionError(13, '拒绝访问')`。在 monitor 里按 `Ctrl + ]` 退出。

### 坑 C：RX 固件把 UART0 改成了 921600

`idf.py monitor` 必须带 `-b 921600`，否则全是乱码：

```powershell
idf.py -p COM12 monitor -b 921600
```

---

## 实测性能

| 指标 | 实测值 | 说明 |
|---|---|---|
| 采样率 | **210 Hz** | TX 发 200 Hz，投递率 100% |
| 子载波数 | 64（128 字节） | 已截断到前 128 字节 |
| RSSI | -43 dBm | 两块板相距约 1.5 米 |
| 解析失败 | 0 | 无丢行 |
| 连续录制 | 60 秒 12621 帧无中断 | |

### 采样率优化过程（53.9 → 341.5 → 210 Hz）

**第一步：定位瓶颈**

怀疑顺序是 TX 发得慢 → 实际把 TX 提到 400 Hz，RX 仍 53.9 Hz，排除发送侧。
再把 `CSI_UART_OUTPUT` 置 0（回调只计数不写串口），STAT 显示 **502—621 Hz**
→ 瓶颈 100% 是回调内同步写串口堵住了 WiFi 任务。

**第二步：逐级优化**

| 改动 | 帧长 | 采样率 |
|---|---|---|
| 初始 | 384 字节 | 53.9 Hz |
| `stbc_htltf2_en = false` | 部分 128 | 88.8 Hz |
| 固件内截断 `len > 128 → 128` | 全部 128 | **341.5 Hz** |
| TX 调回 200 Hz | 128 | **210 Hz** |

**带宽换算**：384 字节帧 hex 编码后约 781 字节/帧，921600 波特率（92 KB/s）
只够 118 Hz；128 字节帧约 267 字节/帧，够 344 Hz。

### 人体动作验证（无人 vs 走动）

| 指标 | 无人 | 走动 | 倍数 |
|---|---|---|---|
| 子载波幅度标准差 | 0.604 | 1.222 | **2.02x** |
| 运动频带能量占比（0.3—5 Hz） | 0.077 | 0.307 | **3.99x** |
| RSSI 标准差 | 0.914 | 1.775 | 1.94x |

热力图上，走动时出现**明显的深色竖直条纹**（人体遮挡直射路径），
帧间变化能量从均值 0.76 升到 0.85、峰值冲到 10（无人时峰值仅 3）。

**结论：人体动作在 CSI 中清晰可见，数据可用于分类建模。**

### 已知限制

- 固件里把帧截断到前 128 字节，只保留 64 个子载波；
  若要做精细频域分析需要恢复 192 子载波，届时必须改二进制输出或提速串口。
- `compare.py` / `plot_csi.py` 会自动丢弃列数不完整的行
  （串口从数据流中间开始时会产生 1 行截断）。


---

## 已验证的调试手段

| 现象 | 命令 |
|---|---|
| 不知道哪个口 | `python tools\list_ports.py` |
| 端口有没有数据 | `python tools\watch.py COM12 921600 20` |
| 芯片活不活 | `esptool.py -p COM12 chip_id` |
| 固件在不在 | `esptool.py -p COM12 read_flash 0x10000 0x40 head.bin`（首字节 `0xE9` 为有效） |
| 一键烧两块板并测量 | `python tools\flash_v2.py` |

---

## 下一步

1. **把两块板拉开到 1.5 米**，重新测采样率
2. 采两组对比数据（无人 / 有人走动），画图确认动作可见
3. 按房间 × 动作采集正式数据集
