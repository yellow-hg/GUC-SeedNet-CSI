$ErrorActionPreference = "Continue"
$py = "F:\newwork\.venv-gpu\Scripts\python.exe"
Set-Location F:\newwork
$outdir = "F:\newwork\results\eval_lodo"
New-Item -ItemType Directory -Force $outdir | Out-Null

function Eval($name, $ckpt, $dataset, $extra) {
    $args = @("-m","omni_csi.run_eval","--ckpt",$ckpt,"--dataset",$dataset) + $extra
    Write-Host "`n--- $name ---"
    & $py -u @args
}

foreach ($t in @("sw","espfi","losnlos","3do")) {
    $ck = "F:\newwork\results\lodo_$t\ckpt.pt"
    if (!(Test-Path $ck)) { Write-Host "MISSING $ck"; continue }
    foreach ($tta in @("none","proto","bounded")) {
        & $py -u -m omni_csi.run_eval --ckpt $ck --dataset $t --tta $tta --pool mean --out "$outdir\lodo_$t`_$tta.json" | Select-String "metrics acc"
    }
    if ($t -ne "3do") {
        foreach ($tta in @("none","proto","bounded")) {
            & $py -u -m omni_csi.run_eval --ckpt $ck --dataset $t --common4 --tta $tta --pool mean --out "$outdir\lodo_$t`_common4_$tta.json" | Select-String "metrics acc"
        }
    }
}

# 真实漂移
$jobs = @(
    @("espfi_env4","F:\newwork\results\espfi_env4\ckpt.pt","espfi"),
    @("espfi_loso1","F:\newwork\results\espfi_loso1\ckpt.pt","espfi"),
    @("3do_day3","F:\newwork\results\3do_day3\ckpt.pt","3do"),
    @("sw_p03","F:\newwork\results\sw_p03\ckpt.pt","p03")
)
foreach ($j in $jobs) {
    $name, $ck, $ds = $j
    if (!(Test-Path $ck)) { Write-Host "MISSING $ck"; continue }
    foreach ($tta in @("none","recenter","proto","full","bounded")) {
        & $py -u -m omni_csi.run_eval --ckpt $ck --dataset $ds --tta $tta --pool mean --out "$outdir\${name}_$tta.json" | Select-String "metrics acc"
    }
}
Write-Host "EVAL DONE"
