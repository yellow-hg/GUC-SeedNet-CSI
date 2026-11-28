$ErrorActionPreference = "Continue"
$py = "F:\newwork\.venv-gpu\Scripts\python.exe"
Set-Location F:\newwork
$out = "F:\newwork\results\eval_remaining"
New-Item -ItemType Directory -Force $out | Out-Null

function Eval($ck, $ds, $extra, $name) {
    $a = @("-u","-m","omni_csi.run_eval","--ckpt",$ck,"--dataset",$ds,
           "--pool","mean","--out","$out\$name.json") + $extra
    & $py @a | Select-String "metrics acc"
}

# LODO 3DO (full 4-class)
$ck = "results\lodo_3do\ckpt.pt"
if (Test-Path $ck) {
    foreach ($tta in @("none","proto","bounded")) {
        Eval $ck "3do" @("--tta",$tta) "lodo_3do_$tta"
    }
}

# ESP-Fi env4 / LOSO1: full 7-class + common4
foreach ($case in @(
    @("espfi_env4","results\espfi_env4\ckpt.pt","espfi"),
    @("espfi_loso1","results\espfi_loso1\ckpt.pt","espfi")
)) {
    $name, $ck, $ds = $case
    if (!(Test-Path $ck)) { continue }
    foreach ($tta in @("none","recenter","proto","full","bounded")) {
        Eval $ck $ds @("--tta",$tta) "${name}_full_$tta"
    }
    foreach ($tta in @("none","proto","bounded")) {
        Eval $ck $ds @("--tta",$tta,"--common4") "${name}_common4_$tta"
    }
}

# 3DO day3 / SW->P03: full label set
foreach ($case in @(
    @("3do_day3","results\3do_day3\ckpt.pt","3do"),
    @("sw_p03","results\sw_p03\ckpt.pt","p03")
)) {
    $name, $ck, $ds = $case
    if (!(Test-Path $ck)) { continue }
    foreach ($tta in @("none","recenter","proto","full","bounded")) {
        Eval $ck $ds @("--tta",$tta) "${name}_full_$tta"
    }
}
Write-Host "REMAINING EVAL DONE"
