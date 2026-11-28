$ErrorActionPreference = "Continue"
$py = "F:\newwork\.venv-gpu\Scripts\python.exe"
Set-Location F:\newwork
$outdir = "F:\newwork\results\eval_common4"
New-Item -ItemType Directory -Force $outdir | Out-Null

# 联合训练 common4：在每个数据集 held-out 上评
$ck = "F:\newwork\results\indomain_common4\ckpt.pt"
if (Test-Path $ck) {
    foreach ($ds in @("sw","espfi","losnlos")) {
        foreach ($tta in @("none","proto","bounded")) {
            & $py -u -m omni_csi.run_eval --ckpt $ck --dataset $ds --common4 --tta $tta --pool mean `
                --threshold --out "$outdir\indomain_common4_$ds`_$tta.json" | Select-String "metrics acc"
        }
    }
}

# LODO common4
foreach ($t in @("sw","espfi","losnlos")) {
    $ck = "F:\newwork\results\lodo_common4_$t\ckpt.pt"
    if (!(Test-Path $ck)) { Write-Host "MISSING $ck"; continue }
    foreach ($tta in @("none","proto","bounded")) {
        & $py -u -m omni_csi.run_eval --ckpt $ck --dataset $t --common4 --tta $tta --pool mean `
            --threshold --out "$outdir\lodo_common4_$t`_$tta.json" | Select-String "metrics acc"
    }
}
Write-Host "COMMON4 EVAL DONE"
