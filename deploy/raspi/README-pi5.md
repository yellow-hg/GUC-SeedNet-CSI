# 守望 · 树莓派 5 部署指南（Pi 5 / 16 GB，CPU）

目标：Pi 5 上**默认无 torch 也能启动**（onnx 快路径）；装了 torch 自动升级为
**三模型 Ensemble3（votes + probs9）**；并支持**在 Pi 上现场校准**（只训线性头）。

---

## 0. Pi 5 能做什么、做不到什么

| 能力 | Pi 5 | 与 PC 对比 |
|---|---|---|
| 三模型集成（A/B/C + votes + probs9） | ✅ 能（torch CPU） | 与 PC 同模型、同契约，速度慢 2–4× |
| ONNX 单模型快路径（无 torch） | ✅ 能（默认） | 快、省内存；无 votes |
| 现场校准（线性头，9×128 参数） | ✅ 能（本机 <5 秒训练） | PC 40 秒是含采集/加载；算法相同 |
| 多房间 / 长时缓存 / 事件库 | ✅ 能（16 GB 内存） | 受磁盘/串口数量限制 |
| 训练骨干 / 微调 SeedNet | ❌ 不能 | 需要 GPU + 大数据，仍在 PC |
| CUDA / GPU 推理 | ❌ 不能 | Pi 5 无 NVIDIA GPU，只能 CPU |
| 采集页面 / 摄像头 | ❌ 不做 | 只有 WiFi CSI 幅度，无图像/音频 |

**一句话**：Pi 5 能做到 PC 的"三模型集成 + 现场校准 + 多房间服务"，
做不到"训练骨干 / GPU 加速"。它不是 PC 的替代品，是**部署端**。

---

## 1. 安装（一条命令）

```bash
# 仓库已拷到 Pi（例如 /home/pi/src/newwork）
cd /home/pi/src/newwork

# 默认：装 onnxruntime + torch（torch 失败会自动降级到 onnx，服务仍可启动）
sudo bash deploy/raspi/install_pi5.sh

# 只要快路径/省内存（不装 torch）
sudo bash deploy/raspi/install_pi5.sh --no-torch

# 指定串口 / 安装目录
sudo bash deploy/raspi/install_pi5.sh --serial-port /dev/ttyACM0 --app-dir /opt/watchman
```

`install_pi5.sh` 会：
1. 读 `/proc/device-tree/model` 确认是 **Raspberry Pi 5**；不是则自动回落 `install_pi.sh`；
2. `apt` 装 `python3-venv / libopenblas / libgomp1 / cpufrequtils`；
3. 建 `watchman` 用户（加入 `dialout`）、建 `/opt/watchman`；
4. 拷 `watchman_seed` + `tools/*.py`（含 ensemble3 / unified 模型定义）+ 三模型权重 + `app/` PWA；
5. 建 venv，装 `requirements-pi.txt`（onnxruntime 必装）+ `uvloop/httptools`；
6. 默认再装 `torch`（CPU 版）；**装失败自动降级 onnx，不阻塞启动**；
7. 写 `/opt/watchman/watchman.env`（`OMP_NUM_THREADS=4`、`WATCHMAN_BACKEND=auto` 等）；
8. 安装 4 个 systemd 服务：`watchman-api`(8321)、`watchman-serial`、`watchman-app`(8080)、`watchman-watchdog`；
9. CPU governor 设 `performance`（可用 `--no-governor` 跳过）；
10. 后端自检 + 启动 + `/health` 检查。

> 非 Pi 5 机器上想试装：`--check-only` 只做静态检查；真装会被自动转到旧脚本（低配 onnx 方案）。

---

## 2. 验证

```bash
systemctl status watchman-api watchman-serial watchman-app watchman-watchdog --no-pager
journalctl -u watchman-serial -n 40 --no-pager
journalctl -u watchman-watchdog -n 20 --no-pager

curl -s http://127.0.0.1:8321/health
curl -s http://127.0.0.1:8321/api/state
curl -sI http://127.0.0.1:8080/
```

`/health` 关键字段：
```json
{"backend": "torch", "ensemble": true,
 "capabilities": {"ensemble": true, "votes": true, "probs9": true, "on_pi_calibration": true},
 "backend_reason": "auto→torch（检测到 torch）", ...}
```
- `backend`：`torch` / `onnx` / `null`（串口进程未启动时）
- `ensemble`：是否三模型（torch 且 A/B/C 权重齐全才 true）
- 若 `backend=null`：看 `journalctl -u watchman-serial`（串口/模型问题）

手动后端检查（不打开串口）：
```bash
cd /opt/watchman/csi_firmware/tools
/opt/watchman/venv/bin/python serial_live.py --backend auto --backend-check
/opt/watchman/venv/bin/python infer_backend.py --backend auto --check
```

---

## 3. 看板与 PWA

- 看板（Seed API）：`http://<Pi5-IP>:8321/`
- PWA 静态（离线缓存/安装到主屏）：`http://<Pi5-IP>:8080/`
- 无路由器：把 Pi 配成热点后手机直连
  ```bash
  sudo bash /home/pi/src/newwork/deploy/raspi/setup_wifi_ap.sh WatchmanPi watchman1234
  ```

四服务各自持久化、开机自启（`systemctl enable`），断电重启后自动恢复；
所有日志在 journald，可 `journalctl -u watchman-serial -f` 实时看。

---

## 4. 双后端：auto / onnx / torch

`/opt/watchman/watchman.env` 里 `WATCHMAN_BACKEND=auto`（默认）：

| 值 | 行为 |
|---|---|
| `auto` | 有 torch 且 A/B/C 权重齐全 → 三模型；否则 **onnx**（无 torch 也能启动） |
| `torch` | 强制三模型；缺 torch/权重会启动失败（日志明确报错） |
| `onnx` | 强制快路径（无 votes，只有 probs9；省内存） |

切换：
```bash
sudo sed -i 's/^WATCHMAN_BACKEND=.*/WATCHMAN_BACKEND=torch/' /opt/watchman/watchman.env
sudo systemctl restart watchman-serial
journalctl -u watchman-serial -n 20 --no-pager
curl -s http://127.0.0.1:8321/health | tr ',' '\n' | grep -E 'backend|ensemble'
```

- **有 torch 但想省内存**：切 `onnx`（实测 RSS 76 MiB vs torch 551 MiB）。
- **无 torch 却设了 torch**：启动失败 → 日志提示 `--backend torch` 需要 torch；改回 auto/onnx。
- 三模型的 `votes/probs9` 只有 torch 路径有；onnx 路径 `ensemble=false`，看板仍显示 probs9。

线程：`OMP_NUM_THREADS=4`、`WATCHMAN_ORT_THREADS=4`（Pi 5 四核）；看门狗会检查
`backend_info.json` 里的 `threads` 是否与预期一致。

---

## 5. 在 Pi 上做现场校准（只训线性头）

```bash
cd /opt/watchman/csi_firmware/tools

# 默认 9 类 × 10 段 × 3 秒（采集约 4.5 分钟；训练 <5 秒）
/opt/watchman/venv/bin/python calibrate_on_pi.py \
    --port /dev/ttyUSB0 --room 主卧

# 快速演示版：每类 10 段 × 2 秒（约 3 分钟）
/opt/watchman/venv/bin/python calibrate_on_pi.py \
    --port /dev/ttyUSB0 --room 主卧 --seconds 2
```

流程：空场 25 秒（可 `--no-baseline` 跳过）→ 每类倒计时采集 → 骨干抽 embedding →
numpy 训练 softmax 线性头 → **按段互斥**切分训练/验证 → 保存
`raw/onsite_head_主卧.npz`（约 9 KB，格式与 `ensemble3._HeadModel` 一致）。

启用房间头：
```bash
sudo sed -i 's|^WATCHMAN_ROOM_HEAD=.*|WATCHMAN_ROOM_HEAD=/opt/watchman/csi_firmware/tools/raw/onsite_head_主卧.npz|' /opt/watchman/watchman.env
sudo systemctl restart watchman-serial
```

说明：
- 只训线性头（9×128+9 参数），**不动骨干**；Pi 5 上训练 <5 秒、全程 CPU；
- 这是"**现场标注数据**"校准，**不是零样本**；换房间需重采；
- 采集需要串口有 CSI 数据；没板子可用 `--from-csv <目录>` 复现流程，
  或用 `--self-test` 验证训练/保存/加载链路（合成数据，仅验代码）。

---

## 6. 散热与性能

Pi 5 在 **≥80 °C 会降频**；三模型 torch 会持续占 CPU，建议：
- 官方 Active Cooler / 金属外壳 + 风扇；确保通风；
- 装 `cpufrequtils` 并设 `performance`（安装脚本已做；散热不足时改回 `ondemand`）；
- 监控：
  ```bash
  vcgencmd measure_temp
  vcgencmd get_throttled     # 0x0 = 正常；非 0 表示曾降频/欠压
  cpufreq-info | grep -E 'governor|frequency'
  ```

### 基准（`bench.py`）

在**开发机 x86_64（Windows，4 线程）**上实测（不是 Pi 5，仅作参考）：

| 后端 | 模型 | 中位延迟 | p95 | 吞吐 | 峰值 RSS |
|---|---|---:|---:|---:|---:|
| onnx 单模型（+现场头） | — | 19.3 ms | 21.4 ms | 51.2 窗/s | 76 MiB |
| torch 单模型 | seednet | 25.2 ms | 27.0 ms | 40.4 窗/s | 544 MiB |
| torch 三模型 Ensemble3 | A+B+C | 37.7 ms | 43.7 ms | 26.7 窗/s | 551 MiB |

Pi 5 目标（Lead 要求）：**单窗 ≤30 ms、吞吐 ≥30 窗/s、常驻 <2 GB**。

按 Cortex-A76 2.4 GHz vs 开发机单核性能（约 2–3× 差距）估算：
- **onnx**：约 40–60 ms/窗、17–25 窗/s → **延迟有风险、吞吐不达标**（需实测/优化）；
- **torch 三模型**：约 90–150 ms/窗、7–11 窗/s → **不满足 ≥30 窗/s**；
- **内存**：torch ≈0.6–1.2 GB、onnx <0.3 GB → **<2 GB 达标**。

结论：**内存目标可达；≤30 ms / ≥30 窗/s 在 Pi 5 上未证实，onnx 卡在边缘、三模型不达标。**
建议：默认 onnx 保实时；需要 votes/probs9 时用 torch，并把推理节拍放宽到 1–2 秒/窗
（串口窗口本身是 2 秒窗，30 窗/s 并非看板必需）。真要追 30 窗/s，可在 PC 侧量化
（int8）或裁剪 C 模型后再拷到 Pi，需要另做精度评估。

---

## 7. 排错

| 现象 | 处理 |
|---|---|
| `backend: null` / `/api/state` 无更新 | `journalctl -u watchman-serial -n 50`；检查串口与模型 |
| auto 没升级到 torch | 看 `journalctl` 是否 `torch 后端不可用`；确认 venv 里 `python -c "import torch"`；权重 4 文件齐全 |
| torch 装失败 | 用 `--no-torch` 重装，或手动 `pip install torch --extra-index-url https://download.pytorch.org/whl/cpu`；失败就用 onnx |
| 串口不存在 | `ls /dev/ttyUSB* /dev/ttyACM*`；换数据线；`dmesg | grep -i tty`；`--serial-port` 指定 |
| 权限不足 | `groups watchman` 应含 dialout；`usermod -aG dialout watchman` 后重启服务 |
| ONNX 加载失败 | 确认 `.onnx` + `.onnx.data` 同目录；`sha256sum` 校对大小 226 KB + 915 KB |
| 8080/8321 被占用 | `ss -lntp | grep -E '8080|8321'`；`systemctl stop` 冲突服务或改 unit 端口 |
| 看门狗反复重启 serial | `journalctl -u watchman-serial` 看崩溃原因；`journalctl -u watchman-watchdog` 看后端/线程告警 |
| 温度过高降频 | 加风扇/散热片；`vcgencmd get_throttled`；临时 governor 改 `ondemand` |

---

## 8. 文件与路径

| 路径 | 内容 |
|---|---|
| `/opt/watchman/watchman_seed/` | API + 看板（seed_api.py） |
| `/opt/watchman/csi_firmware/tools/` | serial_live / infer_backend / onnx_infer / ensemble3 / calibrate_on_pi / bench |
| `/opt/watchman/csi_firmware/tools/raw/` | onnx 两文件 + 3 模型权重 + 现场头 |
| `/opt/watchman/app/` | PWA 静态（8080） |
| `/opt/watchman/venv/` | onnxruntime +（可选）torch + 服务依赖 |
| `/opt/watchman/watchman.env` | 后端/线程/端口/房间头配置 |
| `/opt/watchman/watchdog.sh` | 看门狗（状态 + 后端 + 线程） |

**卸载**：
```bash
sudo systemctl disable --now watchman-api watchman-serial watchman-app watchman-watchdog
sudo rm -f /etc/systemd/system/watchman-{api,serial,app,watchdog}.service
sudo systemctl daemon-reload && sudo rm -rf /opt/watchman
```
