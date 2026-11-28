$ErrorActionPreference = "Continue"
$py = "F:\newwork\.venv-gpu\Scripts\python.exe"
Set-Location F:\newwork
$common = @("-u","-m","omni_csi.train","--mode","espfi_env","--epochs","20","--steps","100",
            "--per-ds","64","--width","24","--channels","4","--w-sup","0","--w-dann","0",
            "--dann","0","--val-every","10")
foreach ($env in @(1,2,3)) {
    $a = $common + @("--env",$env,"--out","results\espfi_env$env")
    Write-Host "`n===== env $env ====="
    & $py @a
}
Write-Host "ENV EXTRA DONE"
