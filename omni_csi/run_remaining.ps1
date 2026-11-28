$ErrorActionPreference = "Continue"
$py = "F:\newwork\.venv-gpu\Scripts\python.exe"
Set-Location F:\newwork

function RunTrain($name, $argsList) {
    Write-Host "`n===== $name ====="
    & $py -u @argsList
    if ($LASTEXITCODE -ne 0) { Write-Host "FAILED: $name exit=$LASTEXITCODE" }
}

$common = @("--epochs","20","--steps","100","--width","24","--channels","4",
            "--w-sup","0","--w-dann","0","--dann","0","--val-every","10")

RunTrain "lodo_3do" (@("-m","omni_csi.train","--mode","lodo","--target","3do",
    "--per-ds","32","--out","results\lodo_3do") + $common)
RunTrain "espfi_env4" (@("-m","omni_csi.train","--mode","espfi_env","--env","4",
    "--per-ds","64","--out","results\espfi_env4") + $common)
RunTrain "espfi_loso1" (@("-m","omni_csi.train","--mode","espfi_loso","--subject","1",
    "--per-ds","64","--out","results\espfi_loso1") + $common)
RunTrain "3do_day3" (@("-m","omni_csi.train","--mode","3do_day","--day","2",
    "--per-ds","32","--out","results\3do_day3") + $common)
RunTrain "sw_p03" (@("-m","omni_csi.train","--mode","p03",
    "--per-ds","64","--out","results\sw_p03") + $common)

Write-Host "REMAINING DONE"
