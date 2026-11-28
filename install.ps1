# 守望 · 一键安装（Windows）
# 用法：右键“使用 PowerShell 运行”，或在 PowerShell 中执行：
#   powershell -ExecutionPolicy Bypass -File F:\newwork\install.ps1
# 可选参数：
#   -VenvPath <路径>   指定虚拟环境；默认自动找 .venv-gpu，找不到则在项目根新建
#   -ModelDir <路径>   模型目录；默认 csi_firmware\tools\raw
#   -SkipDeps          跳过依赖安装（已装好时更快）
#   -SkipSelfTest      跳过自检
#   -CheckOnly         只检查环境，不改动任何东西（CI/排错用）
param(
  [string]$VenvPath = "",
  [string]$ModelDir = "",
  [switch]$SkipDeps,
  [switch]$SkipSelfTest,
  [switch]$CheckOnly
)
$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
if (-not $Root) { $Root = (Get-Location).Path }
$Watch = Join-Path $Root "watchman_seed"
$RawDir = if ($ModelDir) { $ModelDir } else { Join-Path $Root "csi_firmware\tools\raw" }

function Say($m) { Write-Host $m }
function Step($m) { Write-Host ""; Write-Host "== $m" -ForegroundColor Cyan }
function Ok($m) { Write-Host "  [OK] $m" -ForegroundColor Green }
function Warn($m) { Write-Host "  [!] $m" -ForegroundColor Yellow }
function Fail($m, $code = 1) { Write-Host "  [X] $m" -ForegroundColor Red; exit $code }

Say "=============================================="
Say "  守望 Watchman · 一键安装（Windows）"
Say "  项目目录：$Root"
Say "=============================================="

# ---------- 1. Python 与虚拟环境 ----------
Step "1/5 Python 与虚拟环境"
$Py = ""
if ($VenvPath) {
  $cand = Join-Path $VenvPath "Scripts\python.exe"
  if (Test-Path $cand) { $Py = $cand }
  else { Fail "指定的虚拟环境里没有 python.exe：$cand`n     请换一个 -VenvPath，或去掉该参数让脚本自动新建。" 2 }
} elseif (Test-Path (Join-Path $Root ".venv-gpu\Scripts\python.exe")) {
  $Py = Join-Path $Root ".venv-gpu\Scripts\python.exe"
}
if (-not $Py) {
  $sys = Get-Command python -ErrorAction SilentlyContinue
  if (-not $sys) { $sys = Get-Command py -ErrorAction SilentlyContinue }
  if (-not $sys) {
    Fail "没有找到 Python。请先安装 Python 3.10+（勾选 Add to PATH），然后重新运行本脚本。`n     下载：https://www.python.org/downloads/windows/" 2
  }
  if ($CheckOnly) { Fail "没有现成虚拟环境；正式安装会新建 $Root\.venv-gpu 并安装依赖（去掉 -CheckOnly 即可）。" 2 }
  Say "  未发现 .venv-gpu，正在新建虚拟环境（约 1-2 分钟）…"
  & $sys.Source -m venv (Join-Path $Root ".venv-gpu")
  $Py = Join-Path $Root ".venv-gpu\Scripts\python.exe"
  if (-not (Test-Path $Py)) { Fail "虚拟环境创建失败，请检查磁盘空间与权限。" 3 }
}
& $Py -c "import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)"
if ($LASTEXITCODE -ne 0) { Fail "Python 版本过低（需要 3.10+）。请升级后重试。" 2 }
Ok ("Python " + (& $Py -c "import sys;print(sys.version.split()[0])") + "  @ " + $Py)

# ---------- 2. 依赖 ----------
Step "2/5 Python 依赖"
if ($SkipDeps) {
  Warn "已跳过依赖安装（-SkipDeps）"
} else {
  & $Py -c "import torch, fastapi, uvicorn, numpy, onnxruntime" 2>$null
  if ($LASTEXITCODE -ne 0) {
    Say "  缺少核心依赖，开始安装（首次约 3-10 分钟，取决于网络）…"
    if ($CheckOnly) {
      Warn "缺少依赖；正式安装会执行：`"$Py`" -m pip install -r requirements-train.txt"
    } else {
      $req = Join-Path $Root "requirements-train.txt"
      if (-not (Test-Path $req)) { Fail "找不到 $req，请确认项目文件完整。" 4 }
      & $Py -m pip install -r $req
      if ($LASTEXITCODE -ne 0) {
        Fail "依赖安装失败。常见原因与处理：`n     1) 网络/代理问题 → 换镜像：`"$Py`" -m pip install -r requirements-train.txt -i https://mirrors.aliyun.com/pypi/simple/`n     2) 公司网络拦截 → 连手机热点后重试`n     3) 磁盘空间不足 → 至少留 6 GB" 4
      }
    }
  } else { Ok "核心依赖已就绪（torch / fastapi / uvicorn / numpy / onnxruntime）" }
}

# ---------- 3. 模型 ----------
Step "3/5 模型文件"
$haveModel = (Test-Path (Join-Path $RawDir "seednet_final.pth")) -or (Test-Path (Join-Path $RawDir "seednet_onsite.pth"))
if ($haveModel) {
  $names = (Get-ChildItem $RawDir -Filter "*.pth" | Sort-Object Name | Select-Object -First 3 -ExpandProperty Name)
  Ok ("已找到模型：" + ($names -join ", "))
} else {
  $pkg = Join-Path $Root "交付包v1.1\csi_firmware\tools\raw"
  if (Test-Path $pkg) {
    Say "  本地没有模型，正在从交付包复制…"
    if (-not $CheckOnly) {
      New-Item -ItemType Directory -Force -Path $RawDir | Out-Null
      Copy-Item (Join-Path $pkg "seednet_final.pth") $RawDir -ErrorAction SilentlyContinue
      Copy-Item (Join-Path $pkg "super2n_final.pth") $RawDir -ErrorAction SilentlyContinue
      Copy-Item (Join-Path $pkg "cnn_v3.pth") $RawDir -ErrorAction SilentlyContinue
      Copy-Item (Join-Path $pkg "seednet_final.onnx*") $RawDir -ErrorAction SilentlyContinue
    }
  }
  $haveModel = (Test-Path (Join-Path $RawDir "seednet_final.pth"))
  if (-not $haveModel) {
    Fail "缺少模型文件。请把 seednet_final.pth（至少 1 MB）放到：`n     $RawDir`n     或从「交付包v1.1\csi_firmware\tools\raw」复制整个 raw 目录。`n     （模型约 1 MB，文件名必须是 seednet_final.pth）" 5
  }
  Ok "模型已就位"
}

# ---------- 4. 自检 ----------
Step "4/5 平台自检"
if ($SkipSelfTest) {
  Warn "已跳过自检（-SkipSelfTest）"
} else {
  $st = Join-Path $Watch "selftest.py"
  if (-not (Test-Path $st)) { Fail "找不到 $st，项目文件不完整。" 6 }
  Push-Location $Watch
  & $Py selftest.py
  $rc = $LASTEXITCODE
  Pop-Location
  if ($rc -ne 0) {
    Fail "自检没通过（退出码 $rc）。排错：`n     1) 没装 GPU 驱动 → 自检会用 CPU，速度慢但能过；若报 CUDA 错，先升级显卡驱动`n     2) 模型文件放错位置 → 看第 3 步提示的路径`n     3) 端口占用/权限 → 重启一次再试`n     详细输出见上方 6 项 PASS/FAIL 表。" 6
  }
  Ok "自检 6/6 通过"
}

# ---------- 5. 完成 ----------
Step "5/5 下一步"
Say ""
Say "  安装完成。日常使用只需双击：$Root\start_all.bat"
Say "  然后浏览器打开：http://127.0.0.1:8321/"
Say ""
Say "  看板：实时状态 / 多房间切换 / 跌倒告警 / 最近事件 / 一键校准"
Say "  家属说明：docs\用户手册-家属版.md   机构说明：docs\用户手册-机构版.md"
Say ""
if ($CheckOnly) { Say "  （-CheckOnly 模式：未做任何改动）" }
exit 0
