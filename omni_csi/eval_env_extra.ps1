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

foreach ($env in @(1,2,3)) {
    $ck = "results\espfi_env$env\ckpt.pt"
    if (!(Test-Path $ck)) { continue }
    foreach ($tta in @("none","recenter","proto","full","bounded")) {
        Eval $ck "espfi" @("--tta",$tta) "espfi_env${env}_full_$tta"
    }
    foreach ($tta in @("none","proto","bounded")) {
        Eval $ck "espfi" @("--tta",$tta,"--common4") "espfi_env${env}_common4_$tta"
    }
}
Write-Host "ENV EVAL DONE"
