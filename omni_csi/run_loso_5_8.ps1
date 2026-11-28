$ErrorActionPreference = "Continue"
$py = "F:\newwork\.venv-gpu\Scripts\python.exe"
Set-Location F:\newwork
$common = @("-u","-m","omni_csi.train","--mode","espfi_loso","--epochs","20","--steps","100",
            "--per-ds","64","--width","24","--channels","4","--w-sup","0","--w-dann","0",
            "--dann","0","--val-every","10")
foreach ($subj in @(5,6,7,8)) {
    $a = $common + @("--subject",$subj,"--out","results\espfi_loso$subj")
    Write-Host "`n===== LOSO subject $subj ====="
    & $py @a
}
Write-Host "LOSO 5-8 DONE"
