$ErrorActionPreference = "Continue"
$py = "F:\newwork\.venv-gpu\Scripts\python.exe"
Set-Location F:\newwork
$outdir = "F:\newwork\results\uda"
New-Item -ItemType Directory -Force $outdir | Out-Null

foreach ($t in @("sw","espfi","losnlos")) {
    $ck = "results\lodo_common4_$t\ckpt.pt"
    if (!(Test-Path $ck)) { continue }
    & $py -u -m omni_csi.uda_adapt --ckpt $ck --dataset $t --common4 --method tent `
        --epochs 3 --lr 1e-3 --out "$outdir\${t}_tent.json"
    & $py -u -m omni_csi.uda_adapt --ckpt $ck --dataset $t --common4 --method shot `
        --epochs 3 --lr 1e-4 --out "$outdir\${t}_shot.json"
}

Write-Host "UDA DONE"
