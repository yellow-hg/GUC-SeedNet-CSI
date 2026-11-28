$ErrorActionPreference = "Continue"
$py = "F:\newwork\.venv-gpu\Scripts\python.exe"
Set-Location F:\newwork
$out = "F:\newwork\results\eval_final"
New-Item -ItemType Directory -Force $out | Out-Null

function RunEval($argsList) {
    & $py @argsList | Select-String "metrics acc"
}

# A. in-domain full-label model: TTA + threshold
foreach ($ds in @("sw","espfi","losnlos","3do")) {
    foreach ($tta in @("none","recenter","proto","full","bounded")) {
        $a = @("-u","-m","omni_csi.run_eval","--ckpt","results\indomain_erm\ckpt.pt",
               "--dataset",$ds,"--tta",$tta,"--pool","mean",
               "--out","$out\indomain_${ds}_$tta.json")
        RunEval $a
    }
    $a = @("-u","-m","omni_csi.run_eval","--ckpt","results\indomain_erm\ckpt.pt",
           "--dataset",$ds,"--tta","none","--pool","mean","--threshold",
           "--out","$out\indomain_${ds}_threshold.json")
    RunEval $a
}

# B. joint common4 model: TTA + threshold
$ck = "results\indomain_common4\ckpt.pt"
foreach ($ds in @("sw","espfi","losnlos")) {
    foreach ($tta in @("none","proto","bounded")) {
        $a = @("-u","-m","omni_csi.run_eval","--ckpt",$ck,"--dataset",$ds,
               "--common4","--tta",$tta,"--pool","mean","--threshold",
               "--out","$out\joint_common4_${ds}_$tta.json")
        RunEval $a
    }
}

# C. LODO common4: TTA + threshold + few-shot
foreach ($t in @("sw","espfi","losnlos")) {
    $ck = "results\lodo_common4_$t\ckpt.pt"
    if (!(Test-Path $ck)) { continue }
    foreach ($tta in @("none","proto","bounded")) {
        $a = @("-u","-m","omni_csi.run_eval","--ckpt",$ck,"--dataset",$t,
               "--common4","--tta",$tta,"--pool","mean","--threshold",
               "--out","$out\lodo_common4_${t}_$tta.json")
        RunEval $a
    }
    $a = @("-u","-m","omni_csi.fewshot_eval","--ckpt",$ck,"--dataset",$t,
           "--common4","--ks","0,1,2,5,10","--reps","5",
           "--out","$out\lodo_common4_${t}_fewshot.json")
    & $py @a
}

# D. drift sweep on joint common4 model, SW target
$a = @("-u","-m","omni_csi.drift_sweep","--ckpt",$ck,"--dataset","sw","--common4",
       "--kinds","gain,noise,roll,timewarp","--levels","0,1,2,3,4,5",
       "--ttas","none,proto,bounded","--out","results\drift_sweep_joint_common4.json")
& $py @a

Write-Host "FINAL EVAL DONE"
