# 守望 · 树莓派部署指南（Pi 4/5，CPU / 无 torch）

目标：**插卡即用、断电自恢复、无网可用**。树莓派只做两件事：
1. 串口读 ESP32-S3 RX 板的 CSI，用 **onnxruntime（CPU）** 推理；
2. 起一个本地 API + 看板，局域网内手机/电脑可看。

> Pi 上**没有**：CUDA/GPU 加速、训练与现场校准（需要 torch）、摄像头采集页面（collect_gui 在 PC 上用）。
> 现场校准在 PC 上完成后，把校准模型/头部拷到 Pi（见第 8 节）。

---

## 0. 准备

硬件：
- Raspberry Pi 4 或 5（建议 2 GB 内存以上），64 位系统
- microSD 卡（16 GB+）、电源、网线（可选）
- ESP32-S3 RX 板用 USB 接 Pi；正常会枚举为 `/dev/ttyUSB0`（CH343）或 `/dev/ttyACM0`

烧卡：
1. 用 **Raspberry Pi Imager** 选 `Raspberry Pi OS Lite (64-bit, Bookworm)`；
2. 点齿轮：设置用户名/密码、Wi-Fi、**开启 SSH**；
3. 烧写 → 插卡 → 上电，等 1~2 分钟。

第一次登录（把 `pi` 换成你的用户名，IP 换成实际地址）：

```bash
ssh pi@192.168.1.50
```

---

## 1. 把项目拷到 Pi

**方式 A：U 盘**（无网也能用）
```bash
sudo mkdir -p /home/pi/src
# 把整个 newwork 目录拷到 U 盘，插到 Pi 后：
sudo cp -a /media/pi/*/newwork /home/pi/src/
```

**方式 B：scp**（和 Pi 在同一网络，从你的电脑执行）
```bash
scp -r <repo> pi@192.168.1.50:/home/pi/src/newwork
```

确认关键文件存在（缺一不可）：

```bash
ls /home/pi/src/newwork/csi_firmware/tools/raw/seednet_final.onnx \
   /home/pi/src/newwork/csi_firmware/tools/raw/seednet_final.onnx.data \
   /home/pi/src/newwork/csi_firmware/tools/raw/onsite_head_super.npz
```

> `.onnx` 与 `.onnx.data` 必须放在同一目录，缺一个就会加载失败。

---

## 2. 一条命令安装

```bash
cd /home/pi/src/newwork
sudo bash deploy/raspi/install_pi.sh
```

脚本会自动完成：
1. `apt` 安装 `python3-venv / libopenblas / curl`；
2. 建 `/opt/watchman` 目录、建 `watchman` 系统用户并加入 `dialout` 组；
3. 拷代码 + 模型（ONNX 两文件 + 现场头 + 基线）；
4. 建 venv，装 `requirements-pi.txt`（**onnxruntime，不含 torch**）；
5. 写 `/opt/watchman/watchman.env`，安装 3 个 systemd 服务；
6. 自动探测串口（`/dev/ttyUSB0` → `/dev/ttyACM0`）；
7. `raspi-config nonint do_serial 1` 关闭串口登录终端（USB 转串口板其实不依赖它）；
8. **ONNX 后端自检**：`serial_live.py --backend onnx --backend-check`（不通过会停止，不启动服务）；
9. 启动 API + 串口推理 + 看门狗，并等待 `/api/state` 就绪。

常用变体：
```bash
sudo bash deploy/raspi/install_pi.sh --serial-port /dev/ttyACM0
sudo bash deploy/raspi/install_pi.sh --app-dir /opt/watchman --no-uart
sudo bash deploy/raspi/install_pi.sh --skip-venv --no-start   # 只更新代码/服务
bash deploy/raspi/install_pi.sh --check-only                 # 只检查，不改系统
```

---

## 3. 验证

```bash
systemctl status watchman-api --no-pager
systemctl status watchman-serial --no-pager
systemctl status watchman-watchdog --no-pager

journalctl -u watchman-api -n 30 --no-pager
journalctl -u watchman-serial -n 30 --no-pager

curl -s http://127.0.0.1:8321/api/state
curl -s http://127.0.0.1:8321/health
```

期望：
- `api` 是 `active (running)`；
- `serial` 日志出现 `后端就绪：ONNX CPU`，随后每 20 窗打印一行动作；
- `/api/state` 的 `ts` 每 2 秒左右更新（这就是看门狗判断依据）。

再单独验证一次推理（不打开串口，最快排错）：

```bash
cd /opt/watchman/csi_firmware/tools
/opt/watchman/venv/bin/python serial_live.py --backend onnx --backend-check
```

---

## 4. 看板地址

- 树莓派本机：`http://127.0.0.1:8321/`
- 同一局域网手机/电脑：`http://<树莓派IP>:8321/`

查 IP：
```bash
hostname -I
```

**断网可用**：看板、API、串口推理全部在本机/局域网内工作，不需要公网。
只有微信推送（notify_config.json 配置后）需要外网；未配置时告警只写在日志与看板。

---

## 5. 断电自恢复与日常运维

- 三个服务都已 `systemctl enable`：**断电重启后自动拉起**，无需人工。
- 看门狗规则（`watchdog.sh`）：每 30 秒读 `/api/state.ts`；
  - 超过 60 秒没更新 → `systemctl restart watchman-serial`；
  - 连续 3 次仍失败 → 重启 `watchman-api` + `watchman-serial`。
- 日志统一进 journald（不写散落文件）：

```bash
journalctl -u watchman-api -f
journalctl -u watchman-serial -f
journalctl -u watchman-watchdog -f
journalctl -u watchman-serial --since "30 min ago" --no-pager
```

- 常用操作：

```bash
sudo systemctl restart watchman-api watchman-serial
sudo systemctl stop watchman-serial
sudo systemctl disable watchman-watchdog     # 临时关闭看门狗
sudo reboot
```

---

## 6. 无路由器：Pi 当热点，手机直连

```bash
# 如果项目还在源码目录（推荐；热点脚本不依赖安装目录）
cd /home/pi/src/newwork
sudo bash deploy/raspi/setup_wifi_ap.sh WatchmanPi watchman1234

# 如果源码已删、只保留安装目录：先把脚本拷过去，再执行
sudo mkdir -p /opt/watchman/tools
sudo cp /home/pi/src/newwork/deploy/raspi/setup_wifi_ap.sh /opt/watchman/tools/
sudo bash /opt/watchman/tools/setup_wifi_ap.sh WatchmanPi watchman1234
```

手机连接 `WatchmanPi`（密码 `watchman1234`）后打开脚本输出的看板地址（通常 `http://10.42.0.1:8321/`）。
热点模式会断开 Pi 原来的 Wi-Fi；需要外网时插网线或关闭热点。

---

## 7. 排错

### 串口没出现（`/dev/ttyUSB0` 不存在）
```bash
ls -l /dev/ttyUSB* /dev/ttyACM* 2>/dev/null
dmesg | tail -n 30 | grep -i -E "tty|ch34|usb"
lsusb
```
- 换一根**能传数据**的 USB 线（很多线只供电）；
- 确认 RX 板供电正常（板载灯亮）；
- 确认串口没被别的程序占用：`sudo fuser -v /dev/ttyUSB0`；
- 设备名是 `ttyACM0` 时重跑安装脚本并加 `--serial-port /dev/ttyACM0`，或改 `/opt/watchman/watchman.env` 后 `systemctl restart watchman-serial`。

### 串口权限不足（Permission denied）
```bash
groups watchman                     # 应包含 dialout
sudo usermod -aG dialout watchman
sudo systemctl restart watchman-serial
```
仍不行时确认设备权限：`ls -l /dev/ttyUSB0`（应为 `crw-rw---- root dialout`）。

### ONNX 加载失败
典型报错：`ONNX 加载失败 ... .onnx.data ...` 或 `NO_SUCHFILE`。
```bash
ls -l /opt/watchman/csi_firmware/tools/raw/
sha256sum /opt/watchman/csi_firmware/tools/raw/seednet_final.onnx*
```
- 确认 `.onnx` 与 `.onnx.data` 都在、大小约 226 KB + 915 KB；
- 确认 `onsite_head_super.npz` 存在（约 9 KB）；
- 确认 venv 里是 onnxruntime 而不是 onnx：
  `/opt/watchman/venv/bin/python -c "import onnxruntime; print(onnxruntime.__version__, onnxruntime.get_available_providers())"`

### 端口被占用
```bash
sudo ss -lntp | grep 8321
sudo systemctl stop watchman-api
# 若是别的程序占用，改端口：编辑 /etc/systemd/system/watchman-api.service 的 --port，再 daemon-reload
sudo systemctl daemon-reload && sudo systemctl restart watchman-api
```

### 看板打不开
```bash
curl -s http://127.0.0.1:8321/health
sudo ufw status          # 若启用了防火墙
sudo ufw allow 8321/tcp  # 仅局域网可信环境
hostname -I
```
确认手机和 Pi 在同一网段；公司/酒店 Wi-Fi 常开客户端隔离，需用热点或网线。

### 服务反复重启
```bash
journalctl -u watchman-serial -n 100 --no-pager
systemctl show watchman-serial -p NRestarts
```
按日志里的具体报错处理（模型路径 / 串口 / 权限）。

### 校准/训练相关
Pi 上没有 torch，`deploy_calibrate.py`、`collect_gui.py` 都不能在 Pi 运行——这是设计如此，不是故障。校准在 PC 完成后，把新的 `seednet_onsite.onnx`/现场头拷到 Pi（见第 8 节）。

---

## 8. Pi 上没有的东西（如实说明）

| 能力 | Pi 上 | 说明 |
|---|---|---|
| CUDA / GPU 推理 | ❌ | 只用 CPU onnxruntime；Pi 无 NVIDIA GPU |
| 训练 / 微调 | ❌ | 需要 torch + 数据，在 PC 上做 |
| 现场校准（采集→微调） | ❌ | PC 上 `deploy_calibrate.py` 完成后拷模型 |
| 采集页面（collect_gui） | ❌ | 需要桌面/GUI，Pi 作为纯推理端 |
| 图像/音频采集 | ❌ | 本来就不采集，只有 WiFi CSI 幅度 |

**关于 `onsite_head_super.npz`**：这是用 P03 现场数据训练的线性头（embedding → 9 类），
在 P03 同位置 66 段复核 75.8%（无人 20/20、坐着 20/24、行走 10/20、跑步 0/2）。
它是**现场校准口径**，不是零样本：换房间/换位置需要重新采集并生成新头，否则会退化。
数据集边界：1 名受试者、1 个位置；跑步样本仅 2 段，相关结论不作数。

> **Pi 端告警口径**：Pi 只有一个 ONNX 模型（单模型），跌倒概率 ≥0.8 记为 CONFIRMED、0.5~0.8 记为 WATCH；`serial_live` 在 CONFIRMED 时写事件链（可选微信通知）。这**不是** PC 端「双王交叉确认」口径，阈值可在 `onnx_infer.py` 的 `OnnxWatchman(fall_watch=..., fall_confirm=...)` 调整。

更新流程（PC 上）：
1. PC 运行校准 → 得到新的头/模型；
2. 导出 ONNX（`export_onnx.py`，得到 `.onnx` + `.onnx.data`）；
3. 拷到 Pi：`scp seednet_onsite.onnx* pi@<IP>:/opt/watchman/csi_firmware/tools/raw/`；
4. 在 Pi 上 `sudo systemctl restart watchman-serial`（或改 unit 里 `--onnx/--head` 指向新文件）。

---

## 9. 升级与卸载

升级代码（保留模型与 venv）：
```bash
# 把新代码拷到 /home/pi/src/newwork 后
cd /home/pi/src/newwork
sudo bash deploy/raspi/install_pi.sh --skip-venv --no-start
sudo systemctl restart watchman-api watchman-serial
```

卸载：
```bash
sudo systemctl disable --now watchman-api watchman-serial watchman-watchdog
sudo rm -f /etc/systemd/system/watchman-{api,serial,watchdog}.service
sudo systemctl daemon-reload
sudo rm -rf /opt/watchman
sudo userdel watchman
```

---

## 附：性能与文件说明

- PC（本机 CPU）实测 ONNX 推理 **13.4 ms/窗**（200 帧窗）。
  Pi 4 预估 40~70 ms/窗、Pi 5 预估 20~35 ms/窗（**预估，未实机实测**，以 journal 实际节拍为准）。
- 推理节拍由 `serial_live.py --stride 3` 控制（每 3 个原始帧触发一次），窗口为 2 秒。
- 关键文件：

| 路径 | 作用 |
|---|---|
| `/opt/watchman/watchman_seed/` | API + 看板（seed_api.py） |
| `/opt/watchman/csi_firmware/tools/serial_live.py` | 串口 → 窗口 → ONNX 推理 |
| `/opt/watchman/csi_firmware/tools/onnx_infer.py` | 纯 ONNX 后端（无 torch） |
| `/opt/watchman/csi_firmware/tools/raw/` | onnx 两文件 + 现场头 + 基线 |
| `/opt/watchman/venv/` | Python 依赖（onnxruntime/fastapi/uvicorn/pyserial/numpy/pydantic） |
| `/opt/watchman/watchman.env` | 运行时环境变量 |
| `/opt/watchman/watchdog.sh` | 看门狗脚本 |
| `/etc/systemd/system/watchman-*.service` | 三个服务 |

- 环境变量（`/opt/watchman/watchman.env`）：
  - `WATCHMAN_ROOT`：代码根目录（seed_core/config 靠它找 `csi_firmware/tools`）
  - `WATCHMAN_DATA_DIR` / `WATCHMAN_STATE_FILE`：状态与见证链数据目录
  - `WATCHMAN_RAW`：模型目录
  - `WATCHMAN_SERIAL_PORT`：串口设备

- 服务依赖关系：`watchman-serial` 在 `watchman-api` 之后启动；看门狗最后启动，负责探活与重启。

---

**一句话验收**：`sudo bash deploy/raspi/install_pi.sh` 跑完 → 手机打开 `http://<Pi IP>:8321/` 能看到状态；拔电重插 → 服务自动恢复；拔掉网线 → 看板仍可用。
