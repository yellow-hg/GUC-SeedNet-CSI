$ErrorActionPreference = "Continue"
$py = "F:\newwork\.venv-gpu\Scripts\python.exe"
$root = "F:\newwork"
Set-Location $root

function Run($name, $argsList) {
    Write-Host "`n===== $name ====="
    & $py -u -m omni_csi.train @argsList
    if ($LASTEXITCODE -ne 0) { Write-Host "FAILED: $name exit=$LASTEXITCODE" }
}

$common = @("--epochs","20","--steps","100","--width","24","--channels","4","--w-sup","0","--w-dann","0","--dann","0","--val-every","10")

Run "lodo_sw" (@("--mode","lodo","--target","sw","--per-ds","32","--out","results\lodo_sw") + $common)
Run "lodo_espfi" (@("--mode","lodo","--target","espfi","--per-ds","32","--out","results\lodo_espfi") + $common)
Run "lodo_losnlos" (@("--mode","lodo","--target","losnlos","--per-ds","32","--out","results\lodo_losnlos") + $common)
Run "lodo_3do" (@("--mode","lodo","--target","3do","--per-ds","32","--out","results\lodo_3do") + $common)
Run "espfi_env4" (@("--mode","espfi_env","--env","4","--per-ds","64","--out","results\espfi_env4") + $common)
Run "espfi_loso1" (@("--mode","espfi_loso","--subject","1","--per-ds","64","--out","results\espfi_loso1") + $common)
Run "3do_day3" (@("--mode","3do_day","--day","2","--per-ds","32","--out","results\3do_day3") + $common)
Run "sw_p03" (@("--mode","p03","--per-ds","64","--out","results\sw_p03") + $common)
Write-Host "ALL DONE"
