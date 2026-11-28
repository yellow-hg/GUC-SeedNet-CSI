$ErrorActionPreference = "Continue"
$py = "F:\newwork\.venv-gpu\Scripts\python.exe"
Set-Location F:\newwork
$common = @("-u","-m","omni_csi.train","--mode","indomain","--datasets","sw,espfi,losnlos",
            "--common4","--epochs","25","--steps","100","--per-ds","32","--width","24",
            "--channels","4","--w-sup","0","--w-dann","0","--dann","0","--val-every","10")
foreach ($seed in @(1,2)) {
    $a = $common + @("--seed",$seed,"--out","results\indomain_common4_s$seed")
    Write-Host "`n===== seed $seed ====="
    & $py @a
}
Write-Host "SEEDS DONE"
