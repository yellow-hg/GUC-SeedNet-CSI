param(
    [ValidateRange(1024, 65535)][int]$Port = 8765,
    [switch]$NoBrowser
)
$ErrorActionPreference = 'Stop'
$TaskRoot = Split-Path -Parent $PSScriptRoot
$TaskPython = Join-Path $TaskRoot '.venv-gpu\Scripts\python.exe'
$TaskScript = Join-Path $TaskRoot 'csi_firmware\tools\capture_panel.py'
$TaskUrl = 'http://127.0.0.1:' + $Port

function Read-CaptureState {
    try { return Invoke-RestMethod -Uri ($TaskUrl + '/api/state') -TimeoutSec 2 }
    catch { return $null }
}

try {
    $TaskState = Read-CaptureState
    if ($TaskState -and $TaskState.app -eq 'watchman-capture') {
        Write-Host ('Capture panel is already running: ' + $TaskUrl) -ForegroundColor Green
        if (-not $NoBrowser) { Start-Process $TaskUrl }
        exit 0
    }
    $TaskListeners = @(Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction SilentlyContinue)
    if ($TaskListeners.Count -gt 0) {
        throw ('Port ' + $Port + ' is in use by another service. Close that service or run with -Port 8766.')
    }
    if (-not (Test-Path -LiteralPath $TaskPython)) {
        $TaskCommand = Get-Command python -ErrorAction SilentlyContinue
        if (-not $TaskCommand) { throw 'Python was not found. Install the project Python environment first.' }
        $TaskPython = $TaskCommand.Source
    }
    if (-not (Test-Path -LiteralPath $TaskScript)) { throw ('Missing application: ' + $TaskScript) }
    & $TaskPython -c 'import numpy, serial, fastapi, uvicorn'
    if ($LASTEXITCODE -ne 0) {
        throw ('Missing capture dependencies. Run: "' + $TaskPython + '" -m pip install numpy pyserial fastapi uvicorn')
    }
    $TaskLogDir = Join-Path $TaskRoot '审计'
    New-Item -ItemType Directory -Path $TaskLogDir -Force | Out-Null
    $TaskStdout = Join-Path $TaskLogDir ('capture_panel_' + $Port + '.stdout.log')
    $TaskStderr = Join-Path $TaskLogDir ('capture_panel_' + $Port + '.stderr.log')
    $TaskOutputRoot = Join-Path $TaskRoot 'csi_firmware\tools\raw\capture'
    $TaskArgs = @('-X', 'utf8', ('"' + $TaskScript + '"'), '--host', '127.0.0.1', '--port', [string]$Port, '--output-root', ('"' + $TaskOutputRoot + '"'))
    $TaskProcess = Start-Process -FilePath $TaskPython -ArgumentList $TaskArgs -WorkingDirectory $TaskRoot `
        -WindowStyle Hidden -RedirectStandardOutput $TaskStdout -RedirectStandardError $TaskStderr -PassThru
    for ($TaskAttempt = 0; $TaskAttempt -lt 25; $TaskAttempt++) {
        Start-Sleep -Milliseconds 400
        $TaskState = Read-CaptureState
        if ($TaskState -and $TaskState.app -eq 'watchman-capture') {
            Write-Host ('Ready: ' + $TaskUrl) -ForegroundColor Green
            Write-Host 'Select the RX serial port (normally COM12) in the page. Keep TX powered.'
            Write-Host 'Confirm each action label after reviewing signal quality.'
            if (-not $NoBrowser) { Start-Process $TaskUrl }
            exit 0
        }
        if ($TaskProcess.HasExited) { break }
    }
    if (Test-Path -LiteralPath $TaskStderr) { Get-Content -LiteralPath $TaskStderr -Tail 12 }
    throw ('Capture panel did not become ready. Logs: ' + $TaskStderr)
} catch {
    Write-Host $_.Exception.Message -ForegroundColor Red
    exit 1
}
