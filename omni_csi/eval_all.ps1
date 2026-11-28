$ErrorActionPreference = "Continue"
$py = "F:\newwork\.venv-gpu\Scripts\python.exe"
Set-Location F:\newwork
$out = "F:\newwork\results\eval_all"
New-Item -ItemType Directory -Force $out | Out-Null

# 1) 域内多数据集模型：TTA 消融 + 阈值
foreach ($ds in @("sw","espfi","losnlos","3do")) {
    foreach ($tta in @("none","recenter","proto","full","bounded")) {
        & $py -u -m omni_csi.run_eval --ckpt results\indomain_erm\ckpt.pt --dataset $ds --tta $tta --pool mean `
            --out "$out\indomain_${ds}_$tta.json" | Select-String "metrics acc"
    }
    & $py -u -m omni_csi.run_eval --ckpt results\indomain_erm\ckpt.pt --dataset $ds --tta none --pool mean `
        --threshold --out "$out\indomain_${ds}_threshold.json" | Select-String "metrics acc"
}

# 2) LODO 三折：全标签 + common4 + TTA + 阈值
foreach ($t in @("sw","espfi","losnlos")) {
    $ck = "results\lodo_$t\ckpt.pt"
    if (!(Test-Path $ck)) { continue }
    foreach ($tta in @("none","proto","bounded")) {
        & $py -u -m omni_csi.run_eval --ckpt $ck --dataset $t --tta $tta --pool mean `
            --out "$out\lodo_${t}_full_$tta.json" | Select-String "metrics acc"
        & $py -u -m omni_csi.run_eval --ckpt $ck --dataset $t --common4 --tta $tta --pool mean `
            --threshold --out "$out\lodo_${t}_common4_$tta.json" | Select-String "metrics acc"
    }
    & $py -u -m omni_csi.fewshot_eval --ckpt $ck --dataset $t --common4 --ks 0,1,2,5,10 --reps 5 `
        --out "$out\lodo_${t}_common4_fewshot.json"
}

# 3) 联合 common4 模型
$ck = "results\indomain_common4\ckpt.pt"
if (Test-Path $ck) {
    foreach ($ds in @("sw","espfi","losnlos")) {
        foreach ($tta in @("none","proto","bounded")) {
            & $py -u -m omni_csi.run_eval --ckpt $ck --dataset $ds --common4 --tta $tta --pool mean `
                --threshold --out "$out\joint_common4_${ds}_$tta.json" | Select-String "metrics acc"
        }
    }
}

Write-Host "EVAL ALL DONE"
