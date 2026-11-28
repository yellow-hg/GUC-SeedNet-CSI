$ErrorActionPreference = "Continue"
$py = "F:\newwork\.venv-gpu\Scripts\python.exe"
Set-Location F:\newwork
$common = @("--epochs","25","--steps","100","--per-ds","32","--width","24","--channels","4",
            "--w-sup","0","--w-dann","0","--dann","0","--val-every","10","--common4")

function Run($name, $argsList) {
    Write-Host "`n===== $name ====="
    & $py -u -m omni_csi.train @argsList
    if ($LASTEXITCODE -ne 0) { Write-Host "FAILED: $name exit=$LASTEXITCODE" }
}

Run "indomain_common4" (@("--mode","indomain","--datasets","sw,espfi,losnlos","--out","results\indomain_common4") + $common)
Run "lodo_common4_sw" (@("--mode","lodo","--target","sw","--datasets","sw,espfi,losnlos","--out","results\lodo_common4_sw") + $common)
Run "lodo_common4_espfi" (@("--mode","lodo","--target","espfi","--datasets","sw,espfi,losnlos","--out","results\lodo_common4_espfi") + $common)
Run "lodo_common4_losnlos" (@("--mode","lodo","--target","losnlos","--datasets","sw,espfi,losnlos","--out","results\lodo_common4_losnlos") + $common)
Write-Host "COMMON4 DONE"
